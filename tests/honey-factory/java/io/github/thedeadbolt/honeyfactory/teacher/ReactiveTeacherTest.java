package io.github.thedeadbolt.honeyfactory.teacher;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.contract.TeacherMode;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * ADR 0034: a teacher whose detours depend only on what the fly can sense now (the rays, which
 * stop at the first obstacle) and where the honey is or was last seen.
 */
class ReactiveTeacherTest {
	private static final CaptureProjection PANORAMA = CaptureProjection.of(CaptureMode.PANORAMA_310, 248, 128, 64);

	private static TeacherContext context(Grids grid) {
		return new TeacherContext(grid, grid.core, MotorLimits.DEFAULT, 50, 1.62, PANORAMA, 1.5);
	}

	/** Runs the teacher in closed loop with the honey always visible; returns the tick it reached the honey, or -1. */
	private static int run(Grids grid, int[] honey, CameraPose start, int ticks, ReactiveTeacher teacher) {
		TeacherContext context = context(grid);
		teacher.reset(context);
		BodySim body = new BodySim(grid, start);
		SeenMap seen = new SeenMap(grid.core);
		HoneyMemory memory = new HoneyMemory();
		for (int tick = 1; tick <= ticks; tick++) {
			TeacherInput input = Perception.perceive(tick, body.pose(), body.senses(), honey, 1000, context, seen, memory);
			if (TrackBehaviour.reached(input.pose(), honey, context)) {
				return tick;
			}

			body.step(teacher.decide(input).command());
		}

		return -1;
	}

	@Test
	void itWalksStraightAtVisibleHoneyOnOpenFloor() {
		Grids grid = new Grids(25, 6, 25);
		int[] honey = {12, 1, 20};
		grid.wall(honey[0], honey[2], 1);
		ReactiveTeacher teacher = new ReactiveTeacher(60);
		TeacherContext context = context(grid);
		teacher.reset(context);
		BodySim body = new BodySim(grid, new CameraPose(12.5, 1.0, 6.5, 0.0f, 0.0f));

		Teacher.Decision decision = teacher.decide(Perception.perceive(1, body.pose(), body.senses(), honey, 1000, context, new SeenMap(grid.core), new HoneyMemory()));

		assertEquals(TeacherMode.TRACK, decision.mode());
		assertEquals(1.0, decision.command().forward(), 1e-9);
		assertTrue(Math.abs(decision.command().turnRate()) < 1.0);
	}

	@Test
	void aWallBetweenItAndTheHoneyIsWalkedAround() {
		Grids grid = new Grids(25, 6, 25);
		for (int x = 7; x <= 17; x++) {
			grid.wall(x, 12, 2);
		}

		int[] honey = {12, 1, 18};
		grid.wall(honey[0], honey[2], 1);

		int reached = run(grid, honey, new CameraPose(12.5, 1.0, 6.5, 0.0f, 0.0f), 300, new ReactiveTeacher(60));

		assertTrue(reached > 0, "the teacher goes around the wall to the honey");
	}

	@Test
	void anOffsetWallIsWalkedAroundOnTheShorterSide() {
		Grids grid = new Grids(25, 6, 25);
		for (int x = 4; x <= 14; x++) {
			grid.wall(x, 12, 2);
		}

		int[] honey = {12, 1, 18};
		grid.wall(honey[0], honey[2], 1);

		int reached = run(grid, honey, new CameraPose(12.5, 1.0, 6.5, 0.0f, 0.0f), 300, new ReactiveTeacher(60));

		assertTrue(reached > 0 && reached < 150, "reached at tick " + reached);
	}

	@Test
	void itGetsAroundMostRandomWallsBetweenItAndTheHoney() {
		java.util.SplittableRandom random = new java.util.SplittableRandom(34);
		int reached = 0;
		int trials = 40;
		for (int trial = 0; trial < trials; trial++) {
			Grids grid = new Grids(25, 6, 25);
			int wallZ = random.nextInt(9, 15);
			int left = random.nextInt(3, 12);
			int right = random.nextInt(13, 22);
			for (int x = left; x <= right; x++) {
				grid.wall(x, wallZ, 2);
			}

			int[] honey = {random.nextInt(6, 19), 1, random.nextInt(wallZ + 3, 22)};
			grid.wall(honey[0], honey[2], 1);
			CameraPose start = new CameraPose(random.nextInt(6, 19) + 0.5, 1.0, random.nextInt(3, wallZ - 2) + 0.5, (float) random.nextDouble(-180, 180), 0.0f);
			if (run(grid, honey, start, 400, new ReactiveTeacher(60)) > 0) {
				reached++;
			}
		}

		System.out.println("reactive teacher reached " + reached + "/" + trials + " random walls");
		assertTrue(reached >= trials * 9 / 10, "reached " + reached + "/" + trials);
	}

	/** One closed-loop run where the honey counts as visible only along a clear line of sight. */
	record Outcome(int reachedTick, int bumpedTicks, int ticks, int firstSeen, int plannedTicks) {
		Outcome(int reachedTick, int bumpedTicks, int ticks, int firstSeen) {
			this(reachedTick, bumpedTicks, ticks, firstSeen, 0);
		}
	}

	static boolean inSight(Grids grid, CameraPose pose, int[] honey) {
		double[] eye = {pose.x(), pose.y() + 1.62, pose.z()};
		double[] centre = {honey[0] + 0.5, honey[1] + 0.5, honey[2] + 0.5};
		double length = Math.sqrt(Math.pow(centre[0] - eye[0], 2) + Math.pow(centre[1] - eye[1], 2) + Math.pow(centre[2] - eye[2], 2));
		for (double t = 0.1; t < length - 0.6; t += 0.1) {
			int x = (int) Math.floor(eye[0] + (centre[0] - eye[0]) * t / length);
			int y = (int) Math.floor(eye[1] + (centre[1] - eye[1]) * t / length);
			int z = (int) Math.floor(eye[2] + (centre[2] - eye[2]) * t / length);
			if (grid.solid(x, y, z) && !(x == honey[0] && y == honey[1] && z == honey[2])) {
				return false;
			}
		}

		return true;
	}

	static Outcome sighted(Grids grid, int[] honey, CameraPose start, int ticks, Teacher teacher) {
		TeacherContext context = context(grid);
		teacher.reset(context);
		BodySim body = new BodySim(grid, start);
		SeenMap seen = new SeenMap(grid.core);
		HoneyMemory memory = new HoneyMemory();
		int bumped = 0;
		int planned = 0;
		int firstSeen = -1;
		for (int tick = 1; tick <= ticks; tick++) {
			boolean visible = inSight(grid, body.pose(), honey);
			if (visible && firstSeen < 0) {
				firstSeen = tick;
			}

			TeacherInput input = Perception.perceive(tick, body.pose(), body.senses(), honey, visible ? 1000 : 0, context, seen, memory);
			if (TrackBehaviour.reached(input.pose(), honey, context)) {
				return new Outcome(tick, bumped, tick, firstSeen, planned);
			}

			Teacher.Decision decision = teacher.decide(input);
			planned += decision.planned() ? 1 : 0;
			body.step(decision.command());
			if (body.senses().bumped()) {
				bumped++;
			}
		}

		return new Outcome(-1, bumped, ticks, firstSeen, planned);
	}

	/**
	 * A random hiding structure (a straight wall, an L or a U, opening away from the start) between
	 * the start and the honey, as level 3's hiding structures are; null when the honey is unreachable.
	 */
	static Object[] hidingLayout(java.util.SplittableRandom random) {
		Grids grid = new Grids(29, 6, 29);
		int cx = random.nextInt(10, 19);
		int cz = random.nextInt(12, 17);
		int half = random.nextInt(2, 5);
		int depth = random.nextInt(2, 5);
		int kind = random.nextInt(3);
		for (int x = cx - half; x <= cx + half; x++) {
			grid.wall(x, cz, 2);
		}

		if (kind >= 1) {
			for (int z = cz; z <= cz + depth; z++) {
				grid.wall(cx - half, z, 2);
			}
		}

		if (kind == 2) {
			for (int z = cz; z <= cz + depth; z++) {
				grid.wall(cx + half, z, 2);
			}
		}

		int[] honey = {cx + random.nextInt(-half + 1, half), 1, cz + 1 + random.nextInt(0, Math.max(1, depth))};
		grid.clear(honey[0], honey[2]).wall(honey[0], honey[2], 1);
		CameraPose start = new CameraPose(random.nextInt(4, 25) + 0.5, 1.0, random.nextInt(2, cz - 3) + 0.5, (float) random.nextDouble(-180, 180), 0.0f);
		WalkGraph truth = WalkGraph.of(grid, grid.core, SeenMap.everything(grid.core));
		int[] feet = {(int) Math.floor(start.x()), 1, (int) Math.floor(start.z())};
		if (TrackBehaviour.pathBeside(truth, feet, honey, 1.5) == null) {
			return null;
		}

		return new Object[] {grid, honey, start};
	}

	@Test
	void itFindsAndReachesHoneyHiddenInsideRandomStructuresWithoutGrinding() {
		java.util.SplittableRandom random = new java.util.SplittableRandom(2026);
		int trials = 0;
		int reached = 0;
		int bumped = 0;
		int ticks = 0;
		while (trials < 40) {
			Object[] layout = hidingLayout(random);
			if (layout == null) {
				continue;
			}

			trials++;
			Outcome outcome = sighted((Grids) layout[0], (int[]) layout[1], (CameraPose) layout[2], 400, new ReactiveTeacher(60));
			if (outcome.reachedTick() > 0) {
				reached++;
			}

			bumped += outcome.bumpedTicks();
			ticks += outcome.ticks();
		}

		double bumpFraction = bumped / (double) ticks;
		System.out.println("hidden honey: reached " + reached + "/" + trials + ", bumped " + String.format("%.3f", bumpFraction) + " of ticks");
		assertTrue(reached >= trials * 85 / 100, "reached " + reached + "/" + trials);
		assertTrue(bumpFraction < 0.05, "bumped on " + bumpFraction + " of ticks");
	}

	@Test
	void theHybridEscapesUShapedTrapsTheReactiveTeacherCannot() {
		java.util.SplittableRandom random = new java.util.SplittableRandom(4242);
		int reactive = 0;
		int hybrid = 0;
		int planned = 0;
		int trials = 0;
		while (trials < 30) {
			// A U opening away from the honey: the body starts inside it, the honey lies behind its back wall.
			Grids grid = new Grids(29, 6, 29);
			int cx = random.nextInt(10, 19);
			int half = random.nextInt(2, 5);
			int depth = random.nextInt(3, 6);
			int back = 16;
			for (int x = cx - half; x <= cx + half; x++) {
				grid.wall(x, back, 2);
			}

			for (int z = back - depth; z <= back; z++) {
				grid.wall(cx - half, z, 2).wall(cx + half, z, 2);
			}

			int[] honey = {cx + random.nextInt(-1, 2), 1, back + random.nextInt(3, 7)};
			grid.wall(honey[0], honey[2], 1);
			CameraPose start = new CameraPose(cx + 0.5, 1.0, back - 1.5, 0.0f, 0.0f);
			trials++;
			Outcome local = sighted(grid, honey, start, 400, new ReactiveTeacher(60));
			if (local.reachedTick() > 0) {
				reactive++;
			}

			// Fly-brain approach issue 4: A* ticks are labelled, the reactive teacher has none.
			assertEquals(0, local.plannedTicks());
			Outcome planner = sighted(grid, honey, start, 400, new HybridTeacher(60));
			planned += planner.plannedTicks();
			if (planner.reachedTick() > 0) {
				hybrid++;
			}
		}

		assertTrue(planned > 0, "the hybrid labelled no planned tick in a U trap");

		System.out.println("U traps: reactive " + reactive + "/" + trials + ", hybrid " + hybrid + "/" + trials);
		assertTrue(hybrid >= trials * 9 / 10, "hybrid " + hybrid + "/" + trials);
	}

	@Test
	void aDeadEndTurnsInPlaceWithoutWalking() {
		// A pocket open behind the body: walls ahead, left and right within a block.
		Grids grid = new Grids(25, 6, 25).wall(12, 14, 2).wall(11, 13, 2).wall(13, 13, 2).wall(11, 14, 2).wall(13, 14, 2);
		int[] honey = {12, 1, 20};
		grid.wall(honey[0], honey[2], 1);
		ReactiveTeacher teacher = new ReactiveTeacher(60);
		TeacherContext context = context(grid);
		teacher.reset(context);
		CameraPose pose = new CameraPose(12.5, 1.0, 13.5, 0.0f, 0.0f);
		BodySim body = new BodySim(grid, pose);
		SeenMap seen = new SeenMap(grid.core);
		HoneyMemory memory = new HoneyMemory();

		MotorCommand first = teacher.decide(Perception.perceive(1, pose, body.senses(), honey, 1000, context, seen, memory)).command();
		MotorCommand second = teacher.decide(Perception.perceive(2, pose, body.senses(), honey, 1000, context, seen, memory)).command();

		assertEquals(0.0, first.forward(), 1e-9);
		assertEquals(MotorLimits.DEFAULT.maxTurnRate(), Math.abs(first.turnRate()), 1e-9);
		assertEquals(Math.signum(first.turnRate()), Math.signum(second.turnRate()), "it keeps turning the same way");
	}

	@Test
	void aDatasetCanChooseTheHybridTeacher() {
		com.google.gson.JsonObject json = io.github.thedeadbolt.honeyfactory.contract.ClipSettings.defaults().toJson();
		json.getAsJsonObject("teacher").addProperty("kind", "hybrid");
		io.github.thedeadbolt.honeyfactory.contract.ClipSettings settings = io.github.thedeadbolt.honeyfactory.contract.ClipSettings.fromJson(
			io.github.thedeadbolt.honeyfactory.contract.JsonFields.of(json));
		assertEquals(io.github.thedeadbolt.honeyfactory.contract.ClipSettings.TeacherKind.HYBRID, settings.teacher().kind());
		assertTrue(Teachers.of(settings.teacher()) instanceof HybridTeacher);
		assertEquals("hybrid", settings.toJson().getAsJsonObject("teacher").get("kind").getAsString());
	}

	@Test
	void aDatasetCanChooseTheReactiveTeacher() {
		com.google.gson.JsonObject json = io.github.thedeadbolt.honeyfactory.contract.ClipSettings.defaults().toJson();
		assertFalse(json.getAsJsonObject("teacher").has("kind"), "the default teacher writes no kind");
		json.getAsJsonObject("teacher").addProperty("kind", "reactive");

		io.github.thedeadbolt.honeyfactory.contract.ClipSettings settings = io.github.thedeadbolt.honeyfactory.contract.ClipSettings.fromJson(
			io.github.thedeadbolt.honeyfactory.contract.JsonFields.of(json));

		assertEquals(io.github.thedeadbolt.honeyfactory.contract.ClipSettings.TeacherKind.REACTIVE, settings.teacher().kind());
		assertEquals("reactive", settings.toJson().getAsJsonObject("teacher").get("kind").getAsString());
		assertTrue(Teachers.of(settings.teacher()) instanceof ReactiveTeacher);
		json.getAsJsonObject("teacher").addProperty("kind", "telepathic");
		org.junit.jupiter.api.Assertions.assertThrows(io.github.thedeadbolt.honeyfactory.contract.ContractException.class,
			() -> io.github.thedeadbolt.honeyfactory.contract.ClipSettings.fromJson(io.github.thedeadbolt.honeyfactory.contract.JsonFields.of(json)));
	}

	@Test
	void itNeverReadsAPath() throws IOException {
		Path source = Path.of(System.getProperty("user.dir")).resolve("src/main/java/io/github/thedeadbolt/honeyfactory/teacher/ReactiveTeacher.java");
		String text = Files.readString(source, StandardCharsets.UTF_8);

		assertFalse(text.contains("PathPlanner"), "no A* over a remembered map");
		assertFalse(text.contains("pathBeside"), "no planned path to the honey");
	}
}
