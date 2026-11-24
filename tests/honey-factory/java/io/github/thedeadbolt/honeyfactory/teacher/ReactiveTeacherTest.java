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
