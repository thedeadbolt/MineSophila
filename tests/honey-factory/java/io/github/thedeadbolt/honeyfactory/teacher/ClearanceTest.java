package io.github.thedeadbolt.honeyfactory.teacher;

import static org.junit.jupiter.api.Assertions.assertEquals;

import io.github.thedeadbolt.honeyfactory.contract.ClearanceRays;
import io.github.thedeadbolt.honeyfactory.control.Touch;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.junit.jupiter.api.Test;

/**
 * ADR 0034: nine rays measure how far the body's surface is from the first wall and the first
 * drop, and antenna probes feel blocks within reach.
 */
class ClearanceTest {
	private static final double TOLERANCE = Clearance.STEP_BLOCKS + 1e-9;
	private static final int AHEAD = 4;

	@Test
	void aWallAheadIsSeenOnlyByTheForwardRays() {
		Grids grid = new Grids(16, 6, 16);
		for (int x = 6; x <= 8; x++) {
			grid.wall(x, 10, 2);
		}

		ClearanceRays rays = Clearance.cast(grid, grid.core, new CameraPose(7.5, 1.0, 7.5, 0.0f, 0.0f));

		// Facing +z from z = 7.5: the wall's face is at z = 10, 2.5 blocks from the centre and 2.2 from the body's surface.
		assertEquals(2.2, rays.wallBlocks()[AHEAD], TOLERANCE);
		assertEquals(Clearance.MAX_BLOCKS, rays.wallBlocks()[0], "80 degrees left misses the wall");
		assertEquals(Clearance.MAX_BLOCKS, rays.wallBlocks()[8], "80 degrees right misses the wall");
		for (double drop : rays.dropBlocks()) {
			assertEquals(Clearance.MAX_BLOCKS, drop, "a closed arena floor has no drop within six blocks");
		}
	}

	@Test
	void aBodyPressedIntoAWallReadsZero() {
		Grids grid = new Grids(16, 6, 16).wall(7, 8, 2);

		ClearanceRays rays = Clearance.cast(grid, grid.core, new CameraPose(7.5, 1.0, 7.7, 0.0f, 0.0f));

		assertEquals(0.0, rays.wallBlocks()[AHEAD], TOLERANCE);
	}

	@Test
	void aLedgeAheadIsADropNotAWall() {
		// A platform with top 4 (feet at 5) ending at z = 9; the floor below is 4 blocks down.
		Grids grid = new Grids(16, 10, 16).platform(0, 0, 15, 9, 4);

		ClearanceRays rays = Clearance.cast(grid, grid.core, new CameraPose(7.5, 5.0, 8.0, 0.0f, 0.0f));

		assertEquals(1.7, rays.dropBlocks()[AHEAD], TOLERANCE);
		assertEquals(Clearance.MAX_BLOCKS, rays.wallBlocks()[AHEAD]);
	}

	@Test
	void aStepUpIsNeitherAWallNorADrop() {
		Grids grid = new Grids(16, 6, 16).platform(0, 10, 15, 15, 1);

		ClearanceRays rays = Clearance.cast(grid, grid.core, new CameraPose(7.5, 1.0, 7.5, 0.0f, 0.0f));

		assertEquals(Clearance.MAX_BLOCKS, rays.wallBlocks()[AHEAD], "a one-block step is climbed");
	}

	@Test
	void raysTurnWithTheBody() {
		// Facing +z, the body's right is -x (Minecraft yaw turns clockwise seen from above).
		Grids grid = new Grids(16, 6, 16).wall(5, 7, 2);

		ClearanceRays rays = Clearance.cast(grid, grid.core, new CameraPose(7.5, 1.0, 7.5, 0.0f, 0.0f));

		assertEquals(Clearance.MAX_BLOCKS, rays.wallBlocks()[0], "nothing 80 degrees left");
		// The 80-degree ray leaves x = 6 after 1.52 blocks, 1.22 from the body's surface.
		assertEquals(1.22, rays.wallBlocks()[8], TOLERANCE, "the wall to the right");
	}

	@Test
	void touchFeelsOnlyTheSideTheBlockIsOn() {
		Grids grid = new Grids(16, 6, 16).wall(6, 7, 2);

		Touch touch = Clearance.touch(grid, grid.core, new CameraPose(7.5, 1.0, 7.5, 0.0f, 0.0f));

		assertEquals(new Touch(false, false, true), touch);
	}

	@Test
	void touchInFrontAndNothingInOpenSpace() {
		Grids grid = new Grids(16, 6, 16).wall(7, 8, 2);

		assertEquals(new Touch(false, true, false), Clearance.touch(grid, grid.core, new CameraPose(7.5, 1.0, 7.5, 0.0f, 0.0f)));
		assertEquals(new Touch(false, false, false), Clearance.touch(grid, grid.core, new CameraPose(3.5, 1.0, 3.5, 0.0f, 0.0f)));
	}
}
