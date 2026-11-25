package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.contract.Weather;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class SightLinesTest {
	private static final int[] TARGET = {8, 1, 8};
	/** An eye 6 blocks south of the target, slightly above it. */
	private static final double[] EYE = {8.5, 2.62, 14.5};

	@Test
	void anOpenPlatformLeavesEverySightLineClear() {
		assertEquals(1.0, SightLines.clearFraction(grid(), EYE, TARGET));
	}

	@Test
	void aWallBetweenEyeAndTargetBlocksEverything() {
		List<Placement> wall = new ArrayList<>();
		for (int x = 6; x <= 10; x++) {
			for (int y = 1; y <= 3; y++) {
				wall.add(new Placement(x, y, 10, "minecraft:stone"));
			}
		}

		assertEquals(0.0, SightLines.clearFraction(grid(wall.toArray(Placement[]::new)), EYE, TARGET));
	}

	@Test
	void aLowWallHidesOnlyPartOfTheTarget() {
		double clear = SightLines.clearFraction(grid(new Placement(8, 1, 9, "minecraft:stone")), EYE, TARGET);
		assertTrue(clear > 0.0 && clear < 1.0, "clear fraction " + clear);
	}

	/** A teacher aims at the part of half-embedded honey it can see, not at the block's centre. */
	@Test
	void theVisibleCentreMovesToThePartInView() {
		double[] open = SightLines.visibleCentre(grid(), EYE, TARGET);
		double[] lowWall = SightLines.visibleCentre(grid(new Placement(8, 1, 9, "minecraft:stone")), EYE, TARGET);
		assertTrue(open != null && lowWall != null);
		assertTrue(lowWall[1] > open[1] + 0.1, "above a low wall, only the top shows: " + lowWall[1] + " vs " + open[1]);
		// From the south-west, a block in front of the right half leaves the left half and the west face.
		double[] eye = {6.5, 1.5, 14.5};
		double[] side = SightLines.visibleCentre(grid(new Placement(8, 1, 9, "minecraft:stone")), eye, TARGET);
		assertTrue(side != null && side[0] < 8.3, "the visible part lies to the left: " + (side == null ? null : side[0]));
	}

	@Test
	void hiddenHoneyHasNoVisibleCentre() {
		List<Placement> wall = new ArrayList<>();
		for (int x = 6; x <= 10; x++) {
			for (int y = 1; y <= 3; y++) {
				wall.add(new Placement(x, y, 10, "minecraft:stone"));
			}
		}

		assertEquals(null, SightLines.visibleCentre(grid(wall.toArray(Placement[]::new)), EYE, TARGET));
	}

	@Test
	void blocksBehindTheTargetDoNotCount() {
		assertEquals(1.0, SightLines.clearFraction(grid(new Placement(8, 1, 7, "minecraft:stone"), new Placement(8, 2, 8, "minecraft:stone")), new double[] {8.5, 1.5, 14.5}, TARGET));
	}

	@Test
	void shapedBlocksHideOnlyWhatTheyDraw() {
		double[] low = {8.5, 1.3, 14.5};
		assertEquals(0.0, SightLines.clearFraction(grid(new Placement(8, 1, 10, "minecraft:stone")), low, TARGET), "a full cube at eye level");
		double slab = SightLines.clearFraction(grid(row(10, "minecraft:stone_slab[type=bottom,waterlogged=false]")), EYE, TARGET);
		assertTrue(slab > 0.0 && slab < 1.0, "a bottom slab hides the lower part: " + slab);
		double topSlab = SightLines.clearFraction(grid(row(10, "minecraft:stone_slab[type=top,waterlogged=false]")), new double[] {8.5, 1.2, 14.5}, TARGET);
		assertTrue(topSlab > 0.0 && topSlab < 1.0, "a top slab leaves the lower part visible below it: " + topSlab);
		double fence = SightLines.clearFraction(grid(new Placement(8, 1, 10, "minecraft:oak_fence[east=false,north=false,south=false,waterlogged=false,west=false]")), EYE, TARGET);
		assertTrue(fence > 0.5, "a lone fence post hides little: " + fence);
		assertEquals(1.0, SightLines.clearFraction(grid(row(10, "minecraft:oak_leaves[distance=7,persistent=true,waterlogged=false]")), EYE, TARGET),
			"leaves never block an estimate");
		double stairs = SightLines.clearFraction(grid(row(10, "minecraft:stone_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]")), low, TARGET);
		assertEquals(0.0, stairs, "the stair's high side faces the target and fills eye level");
	}

	@Test
	void theShapeTableDescribesSlabsStairsAndFences() {
		assertTrue(BlockShapes.fullCube("minecraft:stone"));
		assertTrue(BlockShapes.fullCube("minecraft:stone_slab[type=double,waterlogged=false]"));
		assertFalse(BlockShapes.fullCube("minecraft:stone_slab[type=bottom,waterlogged=false]"));
		assertFalse(BlockShapes.fullCube("minecraft:oak_leaves[distance=7,persistent=true,waterlogged=false]"));
		assertEquals(List.of(new BlockShapes.Box(0, 0, 0, 16, 8, 16), new BlockShapes.Box(8, 8, 0, 16, 16, 16)),
			BlockShapes.boxes("minecraft:oak_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]"));
		assertEquals(BlockShapes.FULL, BlockShapes.boxes("minecraft:oak_stairs[facing=east,half=bottom,shape=inner_left,waterlogged=false]"), "corner stairs count as cubes");
		assertEquals(5, BlockShapes.boxes("minecraft:oak_fence[east=true,north=false,south=false,waterlogged=false,west=true]").size(), "a post and two rails per side");
		assertTrue(BlockShapes.boxes("minecraft:short_grass").isEmpty());
	}

	private static Placement[] row(int z, String state) {
		List<Placement> blocks = new ArrayList<>();
		for (int x = 6; x <= 10; x++) {
			blocks.add(new Placement(x, 1, z, state));
		}

		return blocks.toArray(Placement[]::new);
	}

	@Test
	void anEyeInsideTheCellSeesNoFace() {
		assertEquals(0.0, SightLines.clearFraction(grid(), new double[] {8.5, 1.5, 8.5}, TARGET));
	}

	@Test
	void theGridReportsOverlapsButNotTouchingFaces() {
		SolidGrid grid = grid(new Placement(3, 1, 3, "minecraft:stone"));
		assertTrue(grid.solid(3, 1, 3));
		assertTrue(grid.solid(0, 0, 0), "the floor is solid");
		assertFalse(grid.solid(-1, 0, 0), "outside the arena is empty");
		assertFalse(grid.intersects(new double[] {2.4, 1.0, 2.4}, new double[] {3.0, 2.8, 3.0}), "touching the block's faces");
		assertTrue(grid.intersects(new double[] {2.5, 1.0, 2.5}, new double[] {3.1, 2.8, 3.1}));
		assertFalse(grid.intersects(new double[] {5.2, 1.0, 5.2}, new double[] {5.8, 2.8, 5.8}), "standing on the floor");
	}

	@Test
	void theGridSaysHowABodyMeetsEachBlock() {
		SolidGrid grid = grid(new Placement(3, 1, 3, "minecraft:oak_fence[east=false,north=false,south=false,waterlogged=false,west=false]"),
			new Placement(4, 1, 3, "minecraft:mud_brick_wall"), new Placement(5, 1, 3, "minecraft:fern"), new Placement(6, 1, 3, "minecraft:stone"));
		assertTrue(grid.collides(3, 1, 3) && grid.tall(3, 1, 3), "a fence is 1.5 high");
		assertTrue(grid.collides(4, 1, 3) && grid.tall(4, 1, 3), "so is a wall");
		assertTrue(grid.solid(5, 1, 3) && !grid.collides(5, 1, 3), "a fern is walked through");
		assertTrue(grid.collides(6, 1, 3) && !grid.tall(6, 1, 3));
		assertFalse(grid.collides(7, 1, 3) || grid.tall(7, 1, 3), "air");
	}

	private static SolidGrid grid(Placement... blocks) {
		Template template = Template.platform("test", 1, 16, 16, 8, "minecraft:light_gray_concrete");
		return SolidGrid.of(new ScenePlan(template, List.of(blocks), null, 6000, Weather.CLEAR));
	}
}
