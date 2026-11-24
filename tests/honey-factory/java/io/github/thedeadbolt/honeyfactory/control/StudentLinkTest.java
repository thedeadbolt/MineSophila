package io.github.thedeadbolt.honeyfactory.control;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.capture.CapturedImages;
import io.github.thedeadbolt.honeyfactory.clip.ClipEnvironment;
import io.github.thedeadbolt.honeyfactory.clip.Student;
import io.github.thedeadbolt.honeyfactory.contract.ClipType;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.contract.Split;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import java.io.IOException;
import java.net.InetAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The student link asks a connected program for each student tick's command (ADR 0033). */
class StudentLinkTest {
	@TempDir
	Path temp;

	private static ControlStep step() {
		CameraPose pose = new CameraPose(10.5, 65.0, -3.25, 90.0F, 15.0F);
		BodySenses senses = BodySenses.of(pose, new double[] {0.1, 0.0, 0.0}, new MotorState(1.8, 0.0), true, false, false, MotorCommand.IDLE);
		return new ControlStep(2, null, null, ControlStep.Executed.STUDENT, MotorState.ZERO, senses, null);
	}

	/** Connects, says hello and answers every request; records the headers it saw. */
	private static CompletableFuture<List<JsonObject>> student(Path file, String token) {
		return CompletableFuture.supplyAsync(() -> {
			List<JsonObject> seen = new ArrayList<>();
			try {
				JsonObject details = JsonFields.parseObject(Files.readString(file, StandardCharsets.UTF_8));
				try (Socket socket = new Socket(InetAddress.getLoopbackAddress(), details.get("port").getAsInt())) {
					JsonObject hello = new JsonObject();
					hello.addProperty("type", "hello");
					hello.addProperty("version", 1);
					hello.addProperty("token", token == null ? details.get("token").getAsString() : token);
					new ControlProtocol.Message(hello, List.of()).write(socket.getOutputStream());
					JsonObject reply = ControlProtocol.Message.read(socket.getInputStream(), 1 << 20).header();
					seen.add(reply);
					if (!"hello".equals(reply.get("type").getAsString())) {
						return seen;
					}

					while (true) {
						ControlProtocol.Message request;
						try {
							request = ControlProtocol.Message.read(socket.getInputStream(), 64 << 20);
						} catch (IOException closed) {
							return seen;
						}

						JsonObject header = request.header();
						seen.add(header);
						JsonObject answer = new JsonObject();
						if ("observation".equals(header.get("type").getAsString())) {
							assertEquals(4 * 2 * 3, request.blobs().getFirst().length);
							answer.addProperty("type", "command");
							JsonObject command = new JsonObject();
							command.addProperty("forward", 1.0);
							command.addProperty("turn_rate", -2.5);
							answer.add("command", command);
						} else {
							answer.addProperty("type", "ok");
						}

						new ControlProtocol.Message(answer, List.of()).write(socket.getOutputStream());
					}
				}
			} catch (IOException e) {
				throw new CompletionException(e);
			}
		});
	}

	@Test
	void asksTheConnectedStudentForEachCommand() throws Exception {
		Path file = this.temp.resolve("honey-factory-student.json");
		try (StudentLink link = StudentLink.open(file)) {
			assertTrue(Files.exists(file));
			CompletableFuture<List<JsonObject>> student = student(file, null);
			link.clipStarted(new Student.ClipStart("ds", "s000001", "s000001-c00", ClipType.APPROACH, Split.TRAIN, 3, 0)).join();
			ClipEnvironment.Frame frame = new ClipEnvironment.Frame(new CameraPose(0, 0, 0, 0F, 0F), 1.0, CapturedImages.withoutTarget(4, 2, new byte[4 * 2 * 3]));
			MotorCommand command = link.command(new Student.Observation("s000001-c00", 1, 0, frame, step(), null)).join();

			assertEquals(new MotorCommand(1.0, 0.0, -2.5, 0.0, false, 0), command);
			link.close();
			List<JsonObject> seen = student.join();
			assertEquals("clip_start", seen.get(1).get("type").getAsString());
			assertEquals("s000001-c00", seen.get(1).get("clip_id").getAsString());
			JsonObject observation = seen.get(2);
			assertEquals("observation", observation.get("type").getAsString());
			assertEquals(0, observation.get("frame_index").getAsInt());
			assertTrue(observation.has("senses"));
			assertFalse(observation.has("truth"), "a student never receives the truth");
		}

		assertFalse(Files.exists(file), "closing deletes the connection file");
	}

	@Test
	void refusesAWrongTokenAndFailsPendingRequestsWhenClosed() throws Exception {
		Path file = this.temp.resolve("honey-factory-student.json");
		StudentLink link = StudentLink.open(file);
		List<JsonObject> seen = student(file, "wrong").join();
		assertEquals("error", seen.getFirst().get("type").getAsString());

		CompletableFuture<Void> pending = link.clipStarted(new Student.ClipStart("ds", "s", "s-c00", ClipType.APPROACH, Split.TRAIN, 1, 0));
		link.close();
		assertThrows(CompletionException.class, pending::join);
	}
}
