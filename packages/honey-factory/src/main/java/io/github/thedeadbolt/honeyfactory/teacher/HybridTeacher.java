package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.contract.TeacherMode;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.jspecify.annotations.Nullable;

/**
 * The reactive teacher's local steering, with planning over what has been seen when local
 * steering is trapped, as Bug2-type planners do (issue #42).
 *
 * <ul>
 *   <li><b>Toward a goal</b> (TRACK or REACQUIRE), it steers as the {@link ReactiveTeacher}
 *       does. When it gets no {@value #PROGRESS_BLOCKS} blocks nearer the goal for
 *       {@value #TRAP_TICKS} ticks (a U-shaped trap, a dead end), it follows A* over the seen
 *       map ({@link TrackBehaviour#approach}). It hands back once {@value #ESCAPE_BLOCKS} blocks
 *       nearer than where it was trapped, or after {@value #MAX_PLAN_TICKS} ticks.
 *   <li><b>Searching</b>, it scans and then searches (by default): one full turn in place,
 *       then it walks to the nearest ground not yet searched and scans again
 *       ({@link SearchBehaviour}, on the seen map's search range). Once nothing is left to
 *       search it wanders as the reactive teacher does. With {@code wanderTicks} it wanders
 *       that many ticks first, or only wanders when negative.
 * </ul>
 *
 * <p>Wandering alone walked to the most open direction near straight ahead until the edge
 * stopped it, never turning to look around, so the data taught "nothing seen, walk ahead".
 *
 * Everything it uses was in view at some point; nothing hidden is read. The {@link EdgeBrake}
 * has the last word.
 */
public final class HybridTeacher implements Teacher {
	static final int TRAP_TICKS = 25;
	static final double PROGRESS_BLOCKS = 0.5;
	static final double ESCAPE_BLOCKS = 2.0;
	static final int MAX_PLAN_TICKS = 80;

	/** Ticks of reactive wandering before frontier search, or -1 to wander only. */
	private final int wanderTicks;
	private final ReactiveTeacher reactive;
	private final SearchBehaviour search = new SearchBehaviour(true);
	private @Nullable TeacherContext context;
	private int @Nullable [] goal;
	private double best = Double.POSITIVE_INFINITY;
	private int bestTick;
	/** The tick planning began, or -1 while steering locally. */
	private int planningSince = -1;
	private double trappedAt;
	private int searchingSince = -1;
	/** Whether this search has found nothing left to search, and wanders instead. */
	private boolean searchDone;

	/** Scans and searches as soon as the honey is out of mind. */
	public HybridTeacher(int reacquireTicks) {
		this(reacquireTicks, 0);
	}

	public HybridTeacher(int reacquireTicks, int wanderTicks) {
		this.reactive = new ReactiveTeacher(reacquireTicks);
		this.wanderTicks = wanderTicks;
	}

	@Override
	public void reset(TeacherContext context) {
		this.context = context;
		this.reactive.reset(context);
		this.search.reset();
		this.goal = null;
		this.best = Double.POSITIVE_INFINITY;
		this.planningSince = -1;
		this.searchingSince = -1;
		this.searchDone = false;
	}

	@Override
	public Decision decide(TeacherInput input) {
		TeacherContext context = this.context;
		if (context == null) {
			throw new IllegalStateException("reset the teacher with a context first");
		}

		Decision local = this.reactive.decide(input);
		int tick = input.tick();
		if (local.mode() == TeacherMode.SEARCH) {
			this.goal = null;
			this.planningSince = -1;
			if (this.searchingSince < 0) {
				this.searchingSince = tick;
				this.search.reset();
				this.searchDone = false;
			}

			if (this.searchDone || this.wanderTicks < 0 || tick - this.searchingSince < this.wanderTicks) {
				return local;
			}

			MotorCommand command = this.search.decide(input, context, null, 0.0);
			if (this.search.exhausted()) {
				this.searchDone = true;
				return local;
			}

			return braked(command, local, input, context);
		}

		this.searchingSince = -1;
		int[] target = local.belief().position();
		if (target == null) {
			return local;
		}

		if (this.goal == null || this.goal[0] != target[0] || this.goal[1] != target[1] || this.goal[2] != target[2]) {
			this.goal = target.clone();
			this.best = Double.POSITIVE_INFINITY;
			this.bestTick = tick;
			this.planningSince = -1;
		}

		double distance = distance(input.pose(), target);
		if (distance < this.best - PROGRESS_BLOCKS) {
			this.best = distance;
			this.bestTick = tick;
		}

		if (this.planningSince >= 0) {
			boolean escaped = distance <= this.trappedAt - ESCAPE_BLOCKS;
			if (escaped || tick - this.planningSince > MAX_PLAN_TICKS || TrackBehaviour.reached(input.pose(), target, context)) {
				this.planningSince = -1;
				this.best = distance;
				this.bestTick = tick;
			}
		} else if (tick - this.bestTick >= TRAP_TICKS && !TrackBehaviour.reached(input.pose(), target, context)) {
			this.planningSince = tick;
			this.trappedAt = distance;
		}

		if (this.planningSince < 0) {
			return local;
		}

		return braked(TrackBehaviour.approach(input, target, context), local, input, context);
	}

	private static Decision braked(MotorCommand command, Decision local, TeacherInput input, TeacherContext context) {
		return new Decision(EdgeBrake.apply(command, input, context), local.mode(), local.belief(), true);
	}

	private static double distance(CameraPose pose, int[] cell) {
		return Math.hypot(cell[0] + 0.5 - pose.x(), cell[2] + 0.5 - pose.z());
	}
}
