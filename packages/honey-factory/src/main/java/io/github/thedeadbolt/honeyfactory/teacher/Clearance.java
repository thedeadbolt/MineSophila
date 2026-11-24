package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.contract.ClearanceRays;
import io.github.thedeadbolt.honeyfactory.control.Touch;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import io.github.thedeadbolt.honeyfactory.scene.SightGrid;

/**
 * How much room the body has (ADR 0034), from the scene's true blocks.
 *
 * <ul>
 *   <li><b>Rays</b>: nine directions from {@value #FIRST_OFFSET} to {@value #LAST_OFFSET}
 *       degrees off the body's yaw (positive to the right). Each gives the distance from the body's
 *       surface to the first wall (a column it cannot walk or step into) and to the first drop (a
 *       ledge deeper than it may fall, or the arena's edge), up to {@value #MAX_BLOCKS} blocks. A
 *       ray stops at nothing else, so it measures only what is in the open. Rays are privileged
 *       truth: labels and scoring, never a sense.
 *   <li><b>Touch</b>: antenna probes {@value #ANTENNA_BLOCKS} blocks from the body's centre, to
 *       the left (-90 and -45 degrees), in front (0) and to the right (45 and 90), each true when
 *       a probe ends in a wall. Touch is a sense, given to the agent like any other.
 * </ul>
 */
public final class Clearance {
	public static final double[] OFFSETS_DEGREES = ClearanceRays.OFFSETS_DEGREES;
	static final int FIRST_OFFSET = -80;
	static final int LAST_OFFSET = 80;
	public static final double MAX_BLOCKS = ClearanceRays.MAX_BLOCKS;
	public static final double STEP_BLOCKS = 0.05;
	public static final double ANTENNA_BLOCKS = 0.7;
	private static final double[] LEFT = {-90, -45};
	private static final double[] FRONT = {0};
	private static final double[] RIGHT = {45, 90};

	private Clearance() {
	}

	/** The rays from {@code pose} (feet position and yaw) through the true blocks of {@code grid}. */
	public static ClearanceRays cast(SightGrid grid, BlockBox core, CameraPose pose) {
		WalkGraph graph = WalkGraph.of(grid, core, SeenMap.everything(core));
		int[] origin = core.min();
		int feet = (int) Math.floor(pose.y()) - origin[1];
		double[] walls = new double[OFFSETS_DEGREES.length];
		double[] drops = new double[OFFSETS_DEGREES.length];
		int steps = (int) Math.ceil((MAX_BLOCKS + TrackBehaviour.BODY_RADIUS) / STEP_BLOCKS);
		for (int ray = 0; ray < OFFSETS_DEGREES.length; ray++) {
			double yaw = Math.toRadians(pose.yawDegrees() + OFFSETS_DEGREES[ray]);
			double forwardX = -Math.sin(yaw);
			double forwardZ = Math.cos(yaw);
			walls[ray] = MAX_BLOCKS;
			drops[ray] = MAX_BLOCKS;
			boolean wall = false;
			boolean drop = false;
			for (int step = 1; step <= steps && !(wall && drop); step++) {
				double t = step * STEP_BLOCKS;
				int x = (int) Math.floor(pose.x() + forwardX * t) - origin[0];
				int z = (int) Math.floor(pose.z() + forwardZ * t) - origin[2];
				WalkGraph.Footing footing = graph.footing(x, feet, z);
				double distance = Math.min(MAX_BLOCKS, Math.max(0.0, t - TrackBehaviour.BODY_RADIUS));
				if (!wall && footing == WalkGraph.Footing.BLOCKED) {
					walls[ray] = distance;
					wall = true;
					// Nothing beyond a wall is in the open.
					drop = true;
				} else if (!drop && footing == WalkGraph.Footing.LEDGE) {
					drops[ray] = distance;
					drop = true;
					wall = true;
				}
			}
		}

		return new ClearanceRays(walls, drops);
	}

	/** How far beside the centre line a corridor's side lines run: just inside the body's half-width. */
	static final double CORRIDOR_HALF_WIDTH = TrackBehaviour.BODY_RADIUS - 0.02;

	/**
	 * Free distance, in blocks from the body's surface, of a body-wide corridor {@code offsetDegrees}
	 * off the body's yaw: the nearest wall or drop along the centre line and two lines just inside
	 * the body's sides, so a direction counts as free only if the whole body passes (ADR 0034).
	 */
	public static double corridor(SightGrid grid, BlockBox core, CameraPose pose, double offsetDegrees) {
		WalkGraph graph = WalkGraph.of(grid, core, SeenMap.everything(core));
		int[] origin = core.min();
		int feet = (int) Math.floor(pose.y()) - origin[1];
		double yaw = Math.toRadians(pose.yawDegrees() + offsetDegrees);
		double forwardX = -Math.sin(yaw);
		double forwardZ = Math.cos(yaw);
		// The body's right, a quarter turn clockwise from its facing.
		double rightX = -forwardZ;
		double rightZ = forwardX;
		int steps = (int) Math.ceil((MAX_BLOCKS + TrackBehaviour.BODY_RADIUS) / STEP_BLOCKS);
		for (int step = 1; step <= steps; step++) {
			double t = step * STEP_BLOCKS;
			for (double side : new double[] {0.0, -CORRIDOR_HALF_WIDTH, CORRIDOR_HALF_WIDTH}) {
				int x = (int) Math.floor(pose.x() + forwardX * t + rightX * side) - origin[0];
				int z = (int) Math.floor(pose.z() + forwardZ * t + rightZ * side) - origin[2];
				WalkGraph.Footing footing = graph.footing(x, feet, z);
				if (footing == WalkGraph.Footing.BLOCKED || footing == WalkGraph.Footing.LEDGE) {
					return Math.min(MAX_BLOCKS, Math.max(0.0, t - TrackBehaviour.BODY_RADIUS));
				}
			}
		}

		return MAX_BLOCKS;
	}

	/** Which antennae, at {@code pose}, end in a wall of {@code grid}. */
	public static Touch touch(SightGrid grid, BlockBox core, CameraPose pose) {
		WalkGraph graph = WalkGraph.of(grid, core, SeenMap.everything(core));
		return new Touch(probes(graph, core, pose, LEFT), probes(graph, core, pose, FRONT), probes(graph, core, pose, RIGHT));
	}

	private static boolean probes(WalkGraph graph, BlockBox core, CameraPose pose, double[] offsets) {
		int[] origin = core.min();
		int feet = (int) Math.floor(pose.y()) - origin[1];
		for (double offset : offsets) {
			double yaw = Math.toRadians(pose.yawDegrees() + offset);
			int x = (int) Math.floor(pose.x() - Math.sin(yaw) * ANTENNA_BLOCKS) - origin[0];
			int z = (int) Math.floor(pose.z() + Math.cos(yaw) * ANTENNA_BLOCKS) - origin[2];
			if (graph.footing(x, feet, z) == WalkGraph.Footing.BLOCKED) {
				return true;
			}
		}

		return false;
	}
}
