package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.contract.ClearanceRays;
import io.github.thedeadbolt.honeyfactory.contract.FrameRecord;
import io.github.thedeadbolt.honeyfactory.contract.TeacherMode;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.jspecify.annotations.Nullable;

/**
 * A teacher whose detours a camera-only fly could copy (ADR 0034). It steers by the nine
 * clearance rays from where it stands. They stop at the first obstacle, so they hold only
 * geometry in the open. It also uses where the honey is, or was last seen. It never plans
 * over a remembered map.
 *
 * <ul>
 *   <li><b>Goal</b>: the honey while it is seen (TRACK). Otherwise its last sighting, for up to
 *       {@code reacquireTicks} after losing it or until arriving there (REACQUIRE). Otherwise
 *       none, and it wanders (SEARCH).
 *   <li><b>Free space</b> (a vector field histogram over the rays): a ray is admissible when
 *       its free distance (nearer of wall and drop) is at least {@value #CLEAR_BLOCKS} blocks,
 *       or reaches the goal. With the goal's own ray admissible, it heads straight for the goal.
 *       Otherwise it takes the admissible ray nearest the goal, and keeps to the side it first
 *       chose until the goal's ray is free again: bug-style wall following, which does not
 *       flip at a symmetric obstacle.
 *   <li><b>Dead end</b>: with no admissible ray it turns in place toward its side.
 *   <li>Forward speed scales with the room straight ahead, and the {@link EdgeBrake} has the
 *       last word, as for the other teacher.
 * </ul>
 */
public final class ReactiveTeacher implements Teacher {
	/** Free distance, in blocks, that makes a ray passable. */
	static final double CLEAR_BLOCKS = 1.5;
	/** How far along the chosen ray the teacher aims, in blocks. */
	static final double AIM_BLOCKS = 2.0;
	/** Room ahead, in blocks, below which forward speed falls off. */
	static final double SLOW_BLOCKS = 2.0;
	private static final int AHEAD = 4;
	/** Extra free distance asked of a ray that would bring the body within reach. */
	static final double REACH_MARGIN_BLOCKS = 0.3;

	private final int reacquireTicks;
	private @Nullable TeacherContext context;
	/** The side kept while following an obstacle: +1 right, -1 left, 0 none. */
	private int side;
	private boolean arrived;

	public ReactiveTeacher(int reacquireTicks) {
		this.reacquireTicks = reacquireTicks;
	}

	@Override
	public void reset(TeacherContext context) {
		this.context = context;
		this.side = 0;
		this.arrived = false;
	}

	@Override
	public Decision decide(TeacherInput input) {
		TeacherContext context = this.context;
		if (context == null) {
			throw new IllegalStateException("reset the teacher with a context first");
		}

		int observed = input.tick() - 1;
		int[] honey = input.honeySeen();
		Decision decision;
		if (honey != null) {
			this.arrived = false;
			decision = new Decision(toward(input, honey, context), TeacherMode.TRACK, new FrameRecord.Belief(FrameRecord.Belief.Source.SEEN, honey.clone(), observed));
		} else {
			int[] last = input.memory().lastSeen();
			if (last != null && !this.arrived && TrackBehaviour.reached(input.pose(), last, context)) {
				this.arrived = true;
			}

			if (last != null && !this.arrived && input.memory().ticksSinceSeen(input.tick()) <= this.reacquireTicks) {
				decision = new Decision(toward(input, last, context), TeacherMode.REACQUIRE, new FrameRecord.Belief(FrameRecord.Belief.Source.MEMORY, last, observed));
			} else {
				decision = new Decision(wander(input, context), TeacherMode.SEARCH, new FrameRecord.Belief(FrameRecord.Belief.Source.NONE, null, observed));
			}
		}

		return new Decision(EdgeBrake.apply(decision.command(), input, context), decision.mode(), decision.belief());
	}

	/** Toward the goal cell {@code goal} (absolute) through free space. */
	private MotorCommand toward(TeacherInput input, int[] goal, TeacherContext context) {
		CameraPose pose = input.pose();
		// Look at and head for the part of the honey in view (its centre when hidden).
		double[] centre = TrackBehaviour.aimPoint(pose, goal, context);
		MotorCommand look = Steering.toward(pose, input.senses(), centre, context.eyeHeight(), context.limits(), false, true);
		if (TrackBehaviour.reached(pose, goal, context)) {
			this.side = 0;
			return look;
		}

		double dx = centre[0] - pose.x();
		double dz = centre[2] - pose.z();
		// Reach is measured to the block's centre, as {@link TrackBehaviour#reached} does.
		double distance = Math.hypot(goal[0] + 0.5 - pose.x(), goal[2] + 0.5 - pose.z());
		double error = Steering.wrap(Math.toDegrees(Math.atan2(-dx, dz)) - pose.yawDegrees());
		// The way still to walk to come within reach, plus a body width: a block beside the
		// honey (or its column) can stop the body just short of reach on a straight line.
		double needed = Math.max(0.0, distance - context.reachDistanceBlocks()) + REACH_MARGIN_BLOCKS;
		double[] offsets = ClearanceRays.OFFSETS_DEGREES;
		boolean[] admissible = new boolean[offsets.length];
		double[] free = new double[offsets.length];
		for (int ray = 0; ray < offsets.length; ray++) {
			free[ray] = Clearance.corridor(context.grid(), context.walkable(), pose, offsets[ray]);
			admissible[ray] = free[ray] >= CLEAR_BLOCKS || free[ray] >= needed;
		}

		double target = Math.max(offsets[0], Math.min(offsets[offsets.length - 1], error));
		double goalFree = Clearance.corridor(context.grid(), context.walkable(), pose, error);
		boolean goalClear = goalFree >= CLEAR_BLOCKS || goalFree >= needed;
		MotorCommand steer;
		if (goalClear && Math.abs(error) <= offsets[offsets.length - 1]) {
			this.side = 0;
			steer = Steering.toward(pose, input.senses(), centre, context.eyeHeight(), context.limits(), true, false);
		} else if (Math.abs(error) > offsets[offsets.length - 1] && this.side == 0) {
			// The goal lies behind the ray fan: turn to it first.
			steer = Steering.toward(pose, input.senses(), centre, context.eyeHeight(), context.limits(), false, false);
		} else {
			int chosen = choose(offsets, admissible, target);
			if (chosen < 0) {
				int turn = this.side != 0 ? this.side : error < 0 ? -1 : 1;
				this.side = turn;
				return new MotorCommand(0.0, 0.0, turn * context.limits().maxTurnRate(), look.pitchRate(), false, 0);
			}

			double yaw = Math.toRadians(pose.yawDegrees() + offsets[chosen]);
			double reach = Math.min(free[chosen], AIM_BLOCKS);
			double[] aim = {pose.x() - Math.sin(yaw) * reach, pose.y(), pose.z() + Math.cos(yaw) * reach};
			steer = Steering.toward(pose, input.senses(), aim, context.eyeHeight(), context.limits(), true, false);
		}

		double ahead = Clearance.corridor(context.grid(), context.walkable(), pose, 0.0);
		double forward = steer.forward() * Math.min(1.0, ahead / SLOW_BLOCKS);
		return new MotorCommand(forward, 0.0, steer.turnRate(), look.pitchRate(), false, 0);
	}

	/**
	 * The admissible ray nearest {@code target}, preferring the side kept while following an
	 * obstacle; it sets that side on first deviating. -1 when none is admissible.
	 */
	private int choose(double[] offsets, boolean[] admissible, double target) {
		int best = -1;
		int bestSided = -1;
		for (int ray = 0; ray < offsets.length; ray++) {
			if (!admissible[ray]) {
				continue;
			}

			if (best < 0 || Math.abs(offsets[ray] - target) < Math.abs(offsets[best] - target)) {
				best = ray;
			}

			boolean onSide = this.side != 0 && (offsets[ray] - target) * this.side >= 0;
			if (onSide && (bestSided < 0 || Math.abs(offsets[ray] - target) < Math.abs(offsets[bestSided] - target))) {
				bestSided = ray;
			}
		}

		int chosen = bestSided >= 0 ? bestSided : best;
		if (chosen >= 0 && this.side == 0) {
			this.side = offsets[chosen] - target >= 0 ? 1 : -1;
		}

		return chosen;
	}

	/**
	 * With no goal: walk into the most open body-wide direction near straight ahead, which keeps
	 * the body moving across the arena while the panorama scans it; boxed in, turn in place.
	 */
	private MotorCommand wander(TeacherInput input, TeacherContext context) {
		CameraPose pose = input.pose();
		double[] offsets = ClearanceRays.OFFSETS_DEGREES;
		double[] free = new double[offsets.length];
		int chosen = -1;
		double score = Double.NEGATIVE_INFINITY;
		for (int ray = 0; ray < offsets.length; ray++) {
			free[ray] = Clearance.corridor(context.grid(), context.walkable(), pose, offsets[ray]);
			double value = free[ray] - Math.abs(offsets[ray]) / 40.0;
			if (free[ray] >= CLEAR_BLOCKS && value > score) {
				score = value;
				chosen = ray;
			}
		}

		if (chosen < 0) {
			this.side = this.side != 0 ? this.side : 1;
			return new MotorCommand(0.0, 0.0, this.side * context.limits().maxTurnRate(), 0.0, false, 0);
		}

		this.side = 0;
		double yaw = Math.toRadians(pose.yawDegrees() + offsets[chosen]);
		double[] aim = {pose.x() - Math.sin(yaw) * AIM_BLOCKS, pose.y(), pose.z() + Math.cos(yaw) * AIM_BLOCKS};
		MotorCommand steer = Steering.toward(pose, input.senses(), aim, context.eyeHeight(), context.limits(), true, false);
		return new MotorCommand(steer.forward() * Math.min(1.0, free[AHEAD] / SLOW_BLOCKS), 0.0, steer.turnRate(), steer.pitchRate(), false, 0);
	}

	private static int nearest(double[] offsets, double target) {
		int best = 0;
		for (int ray = 1; ray < offsets.length; ray++) {
			if (Math.abs(offsets[ray] - target) < Math.abs(offsets[best] - target)) {
				best = ray;
			}
		}

		return best;
	}
}
