package io.github.thedeadbolt.honeyfactory.control;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.HoneyFactory;
import io.github.thedeadbolt.honeyfactory.clip.Student;
import io.github.thedeadbolt.honeyfactory.contract.ClipRecord;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.HexFormat;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * The student link of a student clip dataset (ADR 0033): the generator asks a connected
 * program for each student tick's command. It listens on 127.0.0.1, writes its port and a
 * fresh token to a connection file, and accepts one program, which must say {@code hello}
 * with the token first. After that the generator speaks and the program answers each message
 * once, in the control protocol's framing (ADR 0018):
 *
 * <ul>
 *   <li>{@code clip_start} (dataset, scene and clip ids, clip type, split, frames per tick,
 *       attempt) → {@code ok}; a clip started again replaces its earlier attempt;
 *   <li>{@code observation} (clip id, tick, frame index, width, height, senses; one RGB blob,
 *       the frame that ended the previous tick) → {@code command} with a command object;
 *   <li>{@code clip_end} (clip id and its record, for a kept clip) → {@code ok}.
 * </ul>
 *
 * A student never receives the truth, masks or the teacher's command; those are recorded in
 * the dataset. Requests queue until the program connects. Closing fails every pending request.
 */
public final class StudentLink implements Student, AutoCloseable {
	private static final int MAX_REPLY_BYTES = 1 << 20;

	private record Request(ControlProtocol.Message message, CompletableFuture<JsonObject> reply) {
	}

	private final ServerSocket server;
	private final String token;
	private final Path file;
	private final BlockingQueue<Request> requests = new LinkedBlockingQueue<>();
	private final Thread worker;
	private volatile boolean closed;
	private volatile @Nullable Socket connection;

	private StudentLink(ServerSocket server, String token, Path file) {
		this.server = server;
		this.token = token;
		this.file = file;
		this.worker = new Thread(this::run, "honey-factory-student");
		this.worker.setDaemon(true);
	}

	/** Starts listening and writes {@code file} (port and token), readable only by its owner. */
	public static StudentLink open(Path file) throws IOException {
		ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress());
		byte[] bytes = new byte[32];
		new SecureRandom().nextBytes(bytes);
		StudentLink link = new StudentLink(server, HexFormat.of().formatHex(bytes), file);
		link.writeConnectionFile();
		link.worker.start();
		HoneyFactory.LOGGER.info("Student link listening on 127.0.0.1:{}; connection details in {}", server.getLocalPort(), file);
		return link;
	}

	@Override
	public CompletableFuture<Void> clipStarted(ClipStart start) {
		JsonObject header = header("clip_start");
		header.addProperty("dataset_id", start.datasetId());
		header.addProperty("scene_id", start.sceneId());
		header.addProperty("clip_id", start.clipId());
		header.addProperty("clip_type", start.clipType().jsonName());
		header.addProperty("split", start.split().jsonName());
		header.addProperty("frames_per_tick", start.framesPerTick());
		header.addProperty("attempt", start.attempt());
		return ask(header, List.of(), StudentLink::ok);
	}

	@Override
	public CompletableFuture<MotorCommand> command(Observation observation) {
		JsonObject header = header("observation");
		header.addProperty("clip_id", observation.clipId());
		header.addProperty("tick", observation.tick());
		header.addProperty("frame_index", observation.frameIndex());
		header.addProperty("width", observation.frame().images().width());
		header.addProperty("height", observation.frame().images().height());
		header.add("senses", observation.step().sensesJson());
		return ask(header, List.of(observation.frame().images().rgb()), reply -> {
			expect(reply, "command");
			JsonElement command = reply.get("command");
			if (command == null || !command.isJsonObject()) {
				throw new IllegalStateException("the student's command reply has no command object");
			}

			return ControlProtocol.command(command.getAsJsonObject());
		});
	}

	@Override
	public CompletableFuture<Void> clipEnded(ClipRecord clip) {
		JsonObject header = header("clip_end");
		header.addProperty("clip_id", clip.clipId());
		header.add("record", clip.toJson());
		return ask(header, List.of(), StudentLink::ok);
	}

	/** Stops listening, closes the connection, fails pending requests and deletes the connection file. */
	@Override
	public void close() {
		this.closed = true;
		this.worker.interrupt();
		closeQuietly(this.server);
		Socket open = this.connection;
		if (open != null) {
			closeQuietly(open);
		}

		Request pending;
		while ((pending = this.requests.poll()) != null) {
			pending.reply().completeExceptionally(new IllegalStateException("the student link closed"));
		}

		try {
			Files.deleteIfExists(this.file);
		} catch (IOException e) {
			HoneyFactory.LOGGER.warn("Could not delete {}", this.file, e);
		}
	}

	private <T> CompletableFuture<T> ask(JsonObject header, List<byte[]> blobs, Function<JsonObject, T> answer) {
		CompletableFuture<JsonObject> reply = new CompletableFuture<>();
		if (this.closed) {
			reply.completeExceptionally(new IllegalStateException("the student link is closed"));
		} else {
			this.requests.add(new Request(new ControlProtocol.Message(header, blobs), reply));
		}

		return reply.thenApply(answer);
	}

	private void run() {
		try (Socket socket = this.server.accept()) {
			this.connection = socket;
			ControlProtocol.Message hello = ControlProtocol.Message.read(socket.getInputStream(), MAX_REPLY_BYTES);
			JsonElement given = hello.header().get("token");
			if (!"hello".equals(type(hello.header())) || given == null
				|| !MessageDigest.isEqual(given.getAsString().getBytes(StandardCharsets.US_ASCII), this.token.getBytes(StandardCharsets.US_ASCII))) {
				new ControlProtocol.Message(ControlProtocol.error("UNAUTHORISED", "say hello with the token from the connection file"), List.of()).write(socket.getOutputStream());
				throw new IOException("the student did not authenticate");
			}

			JsonObject welcome = header("hello");
			welcome.addProperty("version", ControlProtocol.PROTOCOL_VERSION);
			new ControlProtocol.Message(welcome, List.of()).write(socket.getOutputStream());
			while (!this.closed) {
				Request request = this.requests.take();
				try {
					request.message().write(socket.getOutputStream());
					JsonObject reply = ControlProtocol.Message.read(socket.getInputStream(), MAX_REPLY_BYTES).header();
					if ("error".equals(type(reply))) {
						throw new IllegalStateException("the student replied with an error: " + reply);
					}

					request.reply().complete(reply);
				} catch (IOException | RuntimeException e) {
					request.reply().completeExceptionally(e);
					throw e;
				}
			}
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
		} catch (IOException | RuntimeException e) {
			if (!this.closed) {
				HoneyFactory.LOGGER.warn("Student link failed", e);
			}
		} finally {
			Request pending;
			while ((pending = this.requests.poll()) != null) {
				pending.reply().completeExceptionally(new IllegalStateException("the student link ended"));
			}

			this.closed = true;
		}
	}

	private void writeConnectionFile() throws IOException {
		JsonObject json = new JsonObject();
		json.addProperty("port", this.server.getLocalPort());
		json.addProperty("token", this.token);
		json.addProperty("kind", "student");
		Path temporary = this.file.resolveSibling(this.file.getFileName() + ".tmp");
		Files.deleteIfExists(temporary);
		try {
			Files.createFile(temporary, PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-------")));
		} catch (UnsupportedOperationException e) {
			Files.createFile(temporary);
		}

		Files.writeString(temporary, json + "\n", StandardCharsets.UTF_8);
		Files.move(temporary, this.file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
	}

	private static JsonObject header(String type) {
		JsonObject header = new JsonObject();
		header.addProperty("type", type);
		return header;
	}

	private static String type(JsonObject header) {
		JsonElement type = header.get("type");
		return type == null || !type.isJsonPrimitive() ? "" : type.getAsString();
	}

	private static void expect(JsonObject reply, String type) {
		if (!type.equals(type(reply))) {
			throw new IllegalStateException("expected a " + type + " reply from the student, got " + reply);
		}
	}

	private static @Nullable Void ok(JsonObject reply) {
		expect(reply, "ok");
		return null;
	}

	private static void closeQuietly(AutoCloseable closeable) {
		try {
			closeable.close();
		} catch (Exception ignored) {
			// Closing is best effort.
		}
	}
}
