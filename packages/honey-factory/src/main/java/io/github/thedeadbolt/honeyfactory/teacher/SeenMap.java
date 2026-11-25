package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.capture.CameraFrame;
import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import io.github.thedeadbolt.honeyfactory.scene.SightGrid;
import io.github.thedeadbolt.honeyfactory.scene.SightLines;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Which cells of the arena have ever been in view: inside the camera's projection, within
 * {@value #RANGE_BLOCKS} blocks, with a clear line from the eye to the cell's centre, or for
 * a block to the centre of one of its faces. Cells
 * are arena-relative, as the scene's {@link SightGrid} indexes them; poses are absolute and
 * converted with the core's minimum corner.
 *
 * <p>This is the teacher's only knowledge of the scene's layout: it plans through blocks it
 * has seen, and searches towards the edge of what it has searched: cells seen from within a
 * search range ({@link #searchRange}), near enough that honey there would have been seen.
 * By default the search range is the seen range, so the two are the same.
 */
public final class SeenMap {
	static final double RANGE_BLOCKS = 32.0;
	/** A step up the body can take (auto-jump) and a drop it may take, in blocks. */
	static final int STEP_UP = 1;
	static final int MAX_DROP = 3;
	private static final int[][] SIDES = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

	private final int[] origin;
	private final int width;
	private final int height;
	private final int length;
	private final boolean[] seen;
	private final boolean[] searched;
	private final double searchRange;
	private int count;

	/** An empty map of {@code core}, the arena's core in absolute coordinates. */
	public SeenMap(BlockBox core) {
		this(core, RANGE_BLOCKS);
	}

	/** An empty map of {@code core} that counts cells seen from within {@code searchRange} blocks as searched. */
	public SeenMap(BlockBox core, double searchRange) {
		if (!(searchRange > 0.0)) {
			throw new IllegalArgumentException("searchRange must be positive, got " + searchRange);
		}

		this.origin = core.min();
		this.width = core.maxX() - core.minX() + 1;
		this.height = core.maxY() - core.minY() + 1;
		this.length = core.maxZ() - core.minZ() + 1;
		this.seen = new boolean[this.width * this.height * this.length];
		this.searched = new boolean[this.seen.length];
		this.searchRange = Math.min(searchRange, RANGE_BLOCKS);
	}

	/**
	 * How far ground counts as searched when the honey must span {@code minVisibleDegrees} to
	 * be seen: a one-block face spans about {@code 1 / d} radians at {@code d} blocks, so
	 * {@code 1 / radians(minVisibleDegrees)} (about 23 blocks at 2.5 degrees), at most
	 * {@value #RANGE_BLOCKS}; the seen range when there is no minimum angle.
	 */
	public static double searchRange(double minVisibleDegrees) {
		return minVisibleDegrees > 0.0 ? Math.min(RANGE_BLOCKS, 1.0 / Math.toRadians(minVisibleDegrees)) : RANGE_BLOCKS;
	}

	/** A map with every cell seen: the true layout, for the generator's own planning, never the teacher's. */
	public static SeenMap everything(BlockBox core) {
		SeenMap map = new SeenMap(core);
		java.util.Arrays.fill(map.seen, true);
		java.util.Arrays.fill(map.searched, true);
		map.count = map.seen.length;
		return map;
	}

	/** A cell's key in sets of cells. */
	public static long key(int x, int y, int z) {
		return ((long) (x & 0xFFFFF) << 40) | ((long) (y & 0xFFFFF) << 20) | (z & 0xFFFFF);
	}

	/** Marks every cell the camera at {@code pose} sees through {@code projection}. */
	public void observe(CameraPose pose, double eyeHeight, CaptureProjection projection, SightGrid grid) {
		CameraFrame camera = CameraFrame.of(pose, eyeHeight);
		double[] eye = {camera.eye()[0] - this.origin[0], camera.eye()[1] - this.origin[1], camera.eye()[2] - this.origin[2]};
		int reach = (int) Math.ceil(RANGE_BLOCKS);
		int minX = Math.max(0, (int) Math.floor(eye[0]) - reach);
		int maxX = Math.min(this.width - 1, (int) Math.floor(eye[0]) + reach);
		int minY = Math.max(0, (int) Math.floor(eye[1]) - reach);
		int maxY = Math.min(this.height - 1, (int) Math.floor(eye[1]) + reach);
		int minZ = Math.max(0, (int) Math.floor(eye[2]) - reach);
		int maxZ = Math.min(this.length - 1, (int) Math.floor(eye[2]) + reach);
		double range = RANGE_BLOCKS * RANGE_BLOCKS;
		double searchRange = this.searchRange * this.searchRange;
		for (int y = minY; y <= maxY; y++) {
			for (int z = minZ; z <= maxZ; z++) {
				for (int x = minX; x <= maxX; x++) {
					int index = index(x, y, z);
					if (this.searched[index]) {
						continue;
					}

					double dx = x + 0.5 - eye[0];
					double dy = y + 0.5 - eye[1];
					double dz = z + 0.5 - eye[2];
					double squared = dx * dx + dy * dy + dz * dz;
					if (squared > range || this.seen[index] && squared > searchRange) {
						continue;
					}

					BlockBox cell = BlockBox.cell(new int[] {x + this.origin[0], y + this.origin[1], z + this.origin[2]});
					int[] relative = {x, y, z};
					if (projection.intersects(camera, cell) && (SightLines.sees(grid, eye, relative) || grid.solid(x, y, z) && SightLines.seesSurface(grid, eye, relative))) {
						if (!this.seen[index]) {
							this.seen[index] = true;
							this.count++;
						}

						this.searched[index] = squared <= searchRange;
					}
				}
			}
		}
	}

	/** Whether arena-relative cell {@code (x, y, z)} has been in view. */
	public boolean seen(int x, int y, int z) {
		return inside(x, y, z) && this.seen[index(x, y, z)];
	}

	/** Whether arena-relative cell {@code (x, y, z)} has been in view from within the search range. */
	public boolean searched(int x, int y, int z) {
		return inside(x, y, z) && this.searched[index(x, y, z)];
	}

	/** The share of {@code reachable} cells searched so far, in [0, 1]; 0 when none is reachable. */
	public double searchedCoverage(Set<Long> reachable) {
		return coverage(this.searched, reachable);
	}

	/** Cells seen so far. */
	public int count() {
		return this.count;
	}

	/** The share of {@code reachable} cells seen so far, in [0, 1]; 0 when none is reachable. */
	public double coverage(Set<Long> reachable) {
		return coverage(this.seen, reachable);
	}

	private double coverage(boolean[] layer, Set<Long> reachable) {
		if (reachable.isEmpty()) {
			return 0.0;
		}

		int seen = 0;
		for (int y = 0; y < this.height; y++) {
			for (int z = 0; z < this.length; z++) {
				for (int x = 0; x < this.width; x++) {
					if (layer[index(x, y, z)] && reachable.contains(key(x, y, z))) {
						seen++;
					}
				}
			}
		}

		return (double) seen / reachable.size();
	}

	/**
	 * Seen cells the body could stand in, by what has been seen ({@code graph} is built on this
	 * map), that border unseen space: the edge between what has been in view and what has not.
	 * Whether an unseen cell is walkable is unknown, so any unseen neighbour counts.
	 */
	public List<int[]> frontiers(WalkGraph graph) {
		return frontiers(this.seen, graph);
	}

	/** Like {@link #frontiers}, on the searched cells: where the search has yet to look closely. */
	public List<int[]> searchFrontiers(WalkGraph graph) {
		return frontiers(this.searched, graph);
	}

	private List<int[]> frontiers(boolean[] layer, WalkGraph graph) {
		List<int[]> frontiers = new ArrayList<>();
		for (int y = 0; y < this.height; y++) {
			for (int z = 0; z < this.length; z++) {
				for (int x = 0; x < this.width; x++) {
					if (!layer[index(x, y, z)] || !graph.walkable(x, y, z)) {
						continue;
					}

					for (int[] side : SIDES) {
						int nx = x + side[0];
						int nz = z + side[1];
						if (inside(nx, y, nz) && !layer[index(nx, y, nz)]) {
							frontiers.add(new int[] {x, y, z});
							break;
						}
					}
				}
			}
		}

		return frontiers;
	}

	/**
	 * Whether the body could stand with its feet in {@code (x, y, z)}: nothing it bumps into
	 * there or above, no tall block below either, and a block to stand on.
	 */
	public static boolean walkable(SightGrid grid, int x, int y, int z) {
		return open(grid, x, y, z) && open(grid, x, y + 1, z) && grid.collides(x, y - 1, z);
	}

	private static boolean open(SightGrid grid, int x, int y, int z) {
		return !grid.collides(x, y, z) && !(y >= 1 && grid.tall(x, y - 1, z));
	}

	/**
	 * The walkable cells reachable from {@code start} within {@code core}'s extent, stepping
	 * to a side neighbour up to {@value #STEP_UP} block up or {@value #MAX_DROP} down. This
	 * uses the true scene, so it serves measurements, never the teacher's decisions.
	 */
	public static Set<Long> reachable(SightGrid grid, BlockBox core, int[] start) {
		int width = core.maxX() - core.minX() + 1;
		int height = core.maxY() - core.minY() + 1;
		int length = core.maxZ() - core.minZ() + 1;
		Set<Long> found = new HashSet<>();
		Deque<int[]> queue = new ArrayDeque<>();
		int[] first = ground(grid, start[0], start[1], start[2], height);
		if (first == null) {
			return found;
		}

		found.add(key(first[0], first[1], first[2]));
		queue.add(first);
		while (!queue.isEmpty()) {
			int[] cell = queue.removeFirst();
			for (int[] side : SIDES) {
				int x = cell[0] + side[0];
				int z = cell[2] + side[1];
				if (x < 0 || z < 0 || x >= width || z >= length) {
					continue;
				}

				for (int y = cell[1] + STEP_UP; y >= cell[1] - MAX_DROP; y--) {
					if (y >= 0 && y < height && walkable(grid, x, y, z)) {
						if (found.add(key(x, y, z))) {
							queue.add(new int[] {x, y, z});
						}

						break;
					}
				}
			}
		}

		return found;
	}

	/** The walkable cell at or just below {@code (x, y, z)}, where a body standing there has its feet. */
	private static int[] ground(SightGrid grid, int x, int y, int z, int height) {
		for (int at = Math.min(y + STEP_UP, height - 1); at >= Math.max(0, y - MAX_DROP); at--) {
			if (walkable(grid, x, at, z)) {
				return new int[] {x, at, z};
			}
		}

		return null;
	}

	private boolean inside(int x, int y, int z) {
		return x >= 0 && y >= 0 && z >= 0 && x < this.width && y < this.height && z < this.length;
	}

	private int index(int x, int y, int z) {
		return (y * this.length + z) * this.width + x;
	}
}
