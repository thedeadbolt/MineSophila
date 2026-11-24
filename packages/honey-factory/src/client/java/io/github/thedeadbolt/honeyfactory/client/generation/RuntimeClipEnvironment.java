package io.github.thedeadbolt.honeyfactory.client.generation;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.client.capture.CaptureService;
import io.github.thedeadbolt.honeyfactory.client.runtime.EnvironmentRuntime;
import io.github.thedeadbolt.honeyfactory.clip.ClipEnvironment;
import io.github.thedeadbolt.honeyfactory.clip.Student;
import io.github.thedeadbolt.honeyfactory.contract.DatasetManifest;
import io.github.thedeadbolt.honeyfactory.control.ControlStep;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.control.StudentLink;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import io.github.thedeadbolt.honeyfactory.generation.GenerationEnvironment;
import io.github.thedeadbolt.honeyfactory.scene.ArenaLayout;
import io.github.thedeadbolt.honeyfactory.scene.PreparedPatch;
import io.github.thedeadbolt.honeyfactory.scene.ScenePlan;
import io.github.thedeadbolt.honeyfactory.world.Baseline;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;
import org.jspecify.annotations.Nullable;

/**
 * Clip generation through the control loop of the running game (M12-2): every frame is a
 * capture of the controlled body's camera, at the end of a tick or at a point it passed
 * during it. The clip's executed command runs in the control step's student slot and the
 * teacher's command is recorded beside it.
 */
public final class RuntimeClipEnvironment implements ClipEnvironment {
	/** The student link's connection file in the game directory (ADR 0033). */
	public static final String STUDENT_CONNECTION_FILE = "honey-factory-student.json";

	private final EnvironmentRuntime runtime;
	private final RuntimeGenerationEnvironment stills;
	private @Nullable StudentLink student;

	public RuntimeClipEnvironment(EnvironmentRuntime runtime) {
		this.runtime = runtime;
		this.stills = new RuntimeGenerationEnvironment(runtime);
	}

	@Override
	public CompletableFuture<Reset> reset(ArenaLayout arena, ScenePlan plan, CameraPose start, CaptureProjection projection, long seed, int framesPerTick) {
		return this.runtime.controlReset(arena, plan, start, projection, seed, framesPerTick).thenApply(result -> new Reset(
			step(result),
			new GenerationEnvironment.SceneReady("control-session-" + result.session(), this.runtime.layoutSha256(), this.runtime.timing().resetSettleTicks(), Baseline.ruleValues())
		));
	}

	@Override
	public CompletableFuture<Step> step(MotorCommand executed, MotorCommand teacher) {
		return this.runtime.controlStep(executed, teacher, ControlStep.Executed.STUDENT).thenApply(RuntimeClipEnvironment::step);
	}

	/** The step's frames in order; the last is the tick's end, at the body's recorded pose. */
	public static Step step(EnvironmentRuntime.ControlResult result) {
		List<CaptureService.Capture> captures = result.frames();
		List<Frame> frames = new ArrayList<>(captures.size());
		for (int i = 0; i < captures.size(); i++) {
			CaptureService.Capture capture = captures.get(i);
			boolean end = i == captures.size() - 1;
			frames.add(new Frame(end ? result.step().truth().pose() : capture.pose(), end ? 1.0 : capture.partialTick(), capture.images()));
		}

		return new Step(result.step(), List.copyOf(frames));
	}

	/** The action bar above the hotbar; captures render the level only, never the HUD. */
	@Override
	public void announce(String message) {
		Minecraft minecraft = Minecraft.getInstance();
		minecraft.execute(() -> minecraft.gui.hud.setOverlayMessage(Component.literal(message), false));
	}

	@Override
	public void end() {
		StudentLink link = this.student;
		this.student = null;
		if (link != null) {
			link.close();
		}

		Minecraft.getInstance().execute(this.runtime::controlEnd);
	}

	/** Opens the student link the first time a student clip dataset asks for its student. */
	@Override
	public synchronized Student student() {
		if (this.student == null) {
			try {
				this.student = StudentLink.open(Minecraft.getInstance().gameDirectory.toPath().resolve(STUDENT_CONNECTION_FILE));
			} catch (IOException e) {
				throw new UncheckedIOException(e);
			}
		}

		return this.student;
	}

	@Override
	public CompletableFuture<PreparedPatch> preparePatch(GenerationEnvironment.PatchRequest request) {
		return this.stills.preparePatch(request);
	}

	@Override
	public DatasetManifest.Software software() {
		return this.stills.software();
	}

	@Override
	public DatasetManifest.RenderEnvironment renderEnvironment() {
		return this.stills.renderEnvironment();
	}

	@Override
	public Executor executor() {
		return Minecraft.getInstance();
	}
}
