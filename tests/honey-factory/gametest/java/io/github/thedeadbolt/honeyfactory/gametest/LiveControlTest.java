package io.github.thedeadbolt.honeyfactory.gametest;

import io.github.thedeadbolt.honeyfactory.HoneyFactory;
import io.github.thedeadbolt.honeyfactory.client.control.ControlServer;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import net.fabricmc.fabric.api.client.gametest.v1.FabricClientGameTest;
import net.fabricmc.fabric.api.client.gametest.v1.context.ClientGameTestContext;
import net.fabricmc.fabric.api.client.gametest.v1.context.TestSingleplayerContext;

/**
 * A hands-off live-control session for an external program, such as the fly brain's
 * {@code run-live --launch} (Slice 10). It creates and claims a Honey Factory dataset world,
 * pins the capture settings the datasets were rendered with, turns off pause-on-lost-focus,
 * starts the control server and keeps the game running until the program writes
 * {@value #STOP_FILE} into the game directory, or until {@code -Dhoneyfactory.liveMinutes}
 * (default 240) pass. Connection details appear in the game directory as usual
 * ({@link ControlServer#CONNECTION_FILE}).
 *
 * <p>{@code -Dhoneyfactory.liveControl=student} starts a student server; the default is
 * privileged, whose true state only lets the program score episodes. Runs only when named
 * ({@code -Dhoneyfactory.gametests=LiveControl}).
 */
public class LiveControlTest implements FabricClientGameTest {
	static final String STOP_FILE = "honey-factory-control.stop";
	private static final String WORLD_NAME = "live-control";
	private static final int START_TIMEOUT_TICKS = 20 * 60;

	@Override
	public void runTest(ClientGameTestContext context) {
		if (GameTestSupport.skippedUnlessNamed(this)) {
			return;
		}

		boolean privileged = !"student".equals(System.getProperty("honeyfactory.liveControl", "privileged"));
		long minutes = Long.parseLong(System.getProperty("honeyfactory.liveMinutes", "240"));
		Path stop = context.computeOnClient(minecraft -> minecraft.gameDirectory.toPath().resolve(STOP_FILE));
		delete(stop);
		GameTestSupport.pinCaptureSettings(context);
		context.runOnClient(minecraft -> minecraft.options.pauseOnLostFocus = false);
		try (TestSingleplayerContext world = GameTestSupport.datasetWorld(context, WORLD_NAME)) {
			GameTestSupport.claim(world, WORLD_NAME);
			CompletableFuture<ControlServer> started = context.computeOnClient(minecraft -> ControlServer.start(0, privileged));
			context.waitFor(minecraft -> started.isDone(), START_TIMEOUT_TICKS);
			ControlServer server = started.join();
			HoneyFactory.LOGGER.info("Live control on 127.0.0.1:{} ({}); write {} to finish", server.port(), privileged ? "privileged" : "student", stop);
			long deadline = System.nanoTime() + minutes * 60_000_000_000L;
			while (!Files.exists(stop) && System.nanoTime() < deadline) {
				context.waitTicks(20);
			}

			HoneyFactory.LOGGER.info("Live control finished: {}", Files.exists(stop) ? "stop file" : "time limit");
		} finally {
			context.runOnClient(minecraft -> ControlServer.stop());
			delete(stop);
		}
	}

	private static void delete(Path file) {
		try {
			Files.deleteIfExists(file);
		} catch (IOException e) {
			throw new UncheckedIOException(e);
		}
	}
}
