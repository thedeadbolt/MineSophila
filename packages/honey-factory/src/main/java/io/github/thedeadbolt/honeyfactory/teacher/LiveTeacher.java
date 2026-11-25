package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.contract.ClipSettings;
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
	/** As new datasets' teachers (dataset issue 13). */
	public static final double MIN_VISIBLE_DEGREES = ClipSettings.DEFAULT_MIN_VISIBLE_DEGREES;

	private final Teacher teacher;
	private final TeacherContext context;
	private final SeenMap seen;
	private final HoneyMemory memory = new HoneyMemory();
	private final int @Nullable [] target;
	private int tick;

	public LiveTeacher(SightGrid grid, BlockBox core, int @Nullable [] target, MotorLimits limits, CaptureProjection projection, double eyeHeight) {
		this(grid, core, target, limits, projection, eyeHeight, ClipSettings.TeacherKind.REALIZABLE);
	}

	/** A live teacher of {@code kind} (ADR 0034), so DAgger labels match the dataset's teacher. */
	public LiveTeacher(SightGrid grid, BlockBox core, int @Nullable [] target, MotorLimits limits, CaptureProjection projection, double eyeHeight, ClipSettings.TeacherKind kind) {
		this.teacher = Teachers.of(new ClipSettings.Teacher(MIN_VISIBLE_PIXELS, REACQUIRE_TICKS, REACH_DISTANCE_BLOCKS, kind, MIN_VISIBLE_DEGREES));
		this.context = new TeacherContext(grid, core, limits, MIN_VISIBLE_PIXELS, eyeHeight, projection, REACH_DISTANCE_BLOCKS, MIN_VISIBLE_DEGREES);
		this.seen = new SeenMap(core, this.context.searchRangeBlocks());
		this.target = target;
		this.teacher.reset(this.context);
	}

	/** The teacher's decision for the next tick, from the step just observed. */
	public Teacher.Decision next(CameraPose pose, BodySenses senses, int visiblePixels) {
		this.tick++;
		return this.teacher.decide(Perception.perceive(this.tick, pose, senses, this.target, visiblePixels, this.context, this.seen, this.memory));
	}
}
