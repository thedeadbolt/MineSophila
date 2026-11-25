package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.scene.SightGrid;

/**
 * What a teacher knows of a clip before it starts: the scene's blocks to look through (only
 * as far as it has seen them), the arena's core in absolute coordinates, the body's limits,
 * how many visible pixels count as seeing the honey, the camera it sees through, how close
 * counts as reaching the honey, and the angle the honey's visible part must span to count as
 * seen (dataset issue 13; 0 for the pixel count alone).
 */
public record TeacherContext(SightGrid grid, BlockBox walkable, MotorLimits limits, int minVisiblePixels, double eyeHeight, CaptureProjection projection, double reachDistanceBlocks,
	double minVisibleDegrees) {
	public TeacherContext {
		if (!(minVisibleDegrees >= 0.0 && minVisibleDegrees < 180.0)) {
			throw new IllegalArgumentException("minVisibleDegrees must be in [0, 180), got " + minVisibleDegrees);
		}
	}

	/** A context that sees the honey by its pixel count alone. */
	public TeacherContext(SightGrid grid, BlockBox walkable, MotorLimits limits, int minVisiblePixels, double eyeHeight, CaptureProjection projection, double reachDistanceBlocks) {
		this(grid, walkable, limits, minVisiblePixels, eyeHeight, projection, reachDistanceBlocks, 0.0);
	}

	/** How far ground counts as searched: see {@link SeenMap#searchRange}. */
	public double searchRangeBlocks() {
		return SeenMap.searchRange(this.minVisibleDegrees);
	}
}
