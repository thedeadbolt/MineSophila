package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.control.BodySenses;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import io.github.thedeadbolt.honeyfactory.scene.SightGrid;
import org.jspecify.annotations.Nullable;

/**
 * The clip generator's teacher for a control session (Slice 10 DAgger): it perceives each
 * observed step exactly as {@code ClipGenerator} does and returns what it would command next,
 * whoever actually drives. A student's own states are then labelled by the same expert whose
 * clips it imitated. Settings are the dataset defaults: 50 visible pixels to see the honey,
 * 60 ticks to re-acquire, 1.5 blocks to reach it.
 */
public final class LiveTeacher {
	public static final int MIN_VISIBLE_PIXELS = 50;
	public static final int REACQUIRE_TICKS = 60;
	public static final double REACH_DISTANCE_BLOCKS = 1.5;

	private final Teacher teacher = new RealizableTeacher(REACQUIRE_TICKS);
	private final TeacherContext context;
	private final SeenMap seen;
	private final HoneyMemory memory = new HoneyMemory();
	private final int @Nullable [] target;
	private int tick;

	public LiveTeacher(SightGrid grid, BlockBox core, int @Nullable [] target, MotorLimits limits, CaptureProjection projection, double eyeHeight) {
		this.context = new TeacherContext(grid, core, limits, MIN_VISIBLE_PIXELS, eyeHeight, projection, REACH_DISTANCE_BLOCKS);
		this.seen = new SeenMap(core);
		this.target = target;
		this.teacher.reset(this.context);
	}

	/** The teacher's decision for the next tick, from the step just observed. */
	public Teacher.Decision next(CameraPose pose, BodySenses senses, int visiblePixels) {
		this.tick++;
		return this.teacher.decide(Perception.perceive(this.tick, pose, senses, this.target, visiblePixels, this.context, this.seen, this.memory));
	}
}
