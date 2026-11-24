package io.github.thedeadbolt.honeyfactory.clip;

import io.github.thedeadbolt.honeyfactory.contract.ClipRecord;
import io.github.thedeadbolt.honeyfactory.contract.ClipType;
import io.github.thedeadbolt.honeyfactory.contract.Split;
import io.github.thedeadbolt.honeyfactory.control.ControlStep;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.teacher.Teacher;
import java.util.concurrent.CompletableFuture;

/**
 * An external program that drives the teacher's ticks of a student clip dataset (ADR 0033).
 * The generator tells it when a clip attempt starts, asks it for each student tick's command
 * from the frame that ended the previous tick, and tells it which clips were kept. Every call
 * returns a future, so waiting for the student never blocks the game thread. A clip started
 * again (a redrawn attempt) replaces the earlier attempt.
 */
public interface Student {
	/** A clip attempt begins: its dataset, scene and clip, and how its frames are laid out. */
	record ClipStart(String datasetId, String sceneId, String clipId, ClipType clipType, Split split, int framesPerTick, int attempt) {
	}

	/**
	 * One student tick: the frame that ended the previous tick (index {@code frameIndex} in the
	 * clip's frames), the step it ended (senses for the student, truth only for scoring), and
	 * the teacher's decision for this tick (its label, never the student's input).
	 */
	record Observation(String clipId, int tick, int frameIndex, ClipEnvironment.Frame frame, ControlStep step, Teacher.Decision teacher) {
	}

	CompletableFuture<Void> clipStarted(ClipStart start);

	CompletableFuture<MotorCommand> command(Observation observation);

	/** A clip was kept, with its final record. */
	CompletableFuture<Void> clipEnded(ClipRecord clip);
}
