package io.github.thedeadbolt.honeyfactory.teacher;

import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.BlockBox;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import io.github.thedeadbolt.honeyfactory.scene.ScenePreview;
import io.github.thedeadbolt.honeyfactory.scene.SceneSpec;
import io.github.thedeadbolt.honeyfactory.scene.SightGrid;
import io.github.thedeadbolt.honeyfactory.scene.SolidGrid;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/**
 * The level-3 live-evaluation scenes (seeds 778 and 779, scenes 0 to 9), rebuilt exactly as the
 * control server builds them, with each teacher driving a kinematic body from the scene's
 * viewpoint for 200 ticks. The honey counts as seen only along a clear line of sight. A teacher
 * the fly is to imitate should solve these scenes, and grind against walls rarely.
 */
class EvaluationScenesBenchTest {
	static final String LEVEL3 = """
		{"preset": "level3", "base": {"type": "platform", "floor": "minecraft:light_gray_concrete"},
		 "parts": [{"type": "hiding_structure", "kinds": ["wall", "corner", "recess", "pillars"]},
		           {"type": "background_structures", "count": [3, 6], "clearance": 3},
		           {"type": "scattered_blocks", "count": [2, 6], "clearance": 3}],
		 "sight": "partly_hidden", "lighting": {"time_of_day_ticks": 6000, "weathers": ["clear"]}}
		""";
	/** As a search clip: see ClipSettings.SEARCH_TICKS. */
	static final int TICKS = 400;
	/** Hidden starts per scene. */
	static final int HIDDEN_STARTS = 3;
	/** As new datasets' teachers (dataset issue 13). */
	static final double MIN_VISIBLE_DEGREES = 2.5;
	private static final CaptureProjection PANORAMA = CaptureProjection.of(CaptureMode.PANORAMA_310, 248, 128, 64);
	/** The clips' capture, for the honey's pixel count and the angle it spans. */
	private static final CaptureProjection CAPTURE = CaptureProjection.of(CaptureMode.PANORAMA_310, 2480, 1280, 1024);

	/** The arena's arena-relative grid seen in absolute coordinates, for the body and sight lines. */
	record Absolute(SightGrid grid, int[] origin) implements SightGrid {
		@Override
		public boolean solid(int x, int y, int z) {
			return this.grid.solid(x - this.origin[0], y - this.origin[1], z - this.origin[2]);
		}

		@Override
		public boolean collides(int x, int y, int z) {
			return this.grid.collides(x - this.origin[0], y - this.origin[1], z - this.origin[2]);
		}

		@Override
		public boolean tall(int x, int y, int z) {
			return this.grid.tall(x - this.origin[0], y - this.origin[1], z - this.origin[2]);
		}

		@Override
		public boolean blocks(int x, int y, int z, double[] from, double[] to) {
			return solid(x, y, z);
		}
	}

	record Score(int reached, int scenes, int bumped, int ticks, int neverSeen) {
		@Override
		public String toString() {
			return String.format("reached %d/%d, bumped on %.3f of ticks, honey never seen in %d", this.reached, this.scenes, this.bumped / (double) Math.max(1, this.ticks),
				this.neverSeen);
		}
	}

	/**
	 * Whether any part of the honey block is in clear view of the eye: a line to its centre, a
	 * face centre or an inset corner passes no other solid block. The game counts the honey as
	 * seen from 50 visible pixels of a 2480-wide panorama, a sliver of the block, so one clear
	 * line is the closer stand-in.
	 */
	static boolean inSight(SightGrid absolute, CameraPose pose, int[] honey) {
		double[] eye = {pose.x(), pose.y() + 1.62, pose.z()};
		double inset = 0.15;
		java.util.List<double[]> points = new java.util.ArrayList<>();
		points.add(new double[] {0.5, 0.5, 0.5});
		for (int axis = 0; axis < 3; axis++) {
			for (double side : new double[] {inset, 1 - inset}) {
				double[] face = {0.5, 0.5, 0.5};
				face[axis] = side;
				points.add(face);
			}
		}

		for (double x : new double[] {inset, 1 - inset}) {
			for (double y : new double[] {inset, 1 - inset}) {
				for (double z : new double[] {inset, 1 - inset}) {
					points.add(new double[] {x, y, z});
				}
			}
		}

		for (double[] point : points) {
			if (clearLine(absolute, eye, new double[] {honey[0] + point[0], honey[1] + point[1], honey[2] + point[2]}, honey)) {
				return true;
			}
		}

		return false;
	}

	private static boolean clearLine(SightGrid absolute, double[] eye, double[] target, int[] honey) {
		double length = Math.sqrt(Math.pow(target[0] - eye[0], 2) + Math.pow(target[1] - eye[1], 2) + Math.pow(target[2] - eye[2], 2));
		for (double t = 0.1; t < length; t += 0.1) {
			int x = (int) Math.floor(eye[0] + (target[0] - eye[0]) * t / length);
			int y = (int) Math.floor(eye[1] + (target[1] - eye[1]) * t / length);
			int z = (int) Math.floor(eye[2] + (target[2] - eye[2]) * t / length);
			if (x == honey[0] && y == honey[1] && z == honey[2]) {
				return true;
			}

			if (absolute.solid(x, y, z)) {
				return false;
			}
		}

		return true;
	}

	static Score score(Supplier<Teacher> teachers, boolean print) {
		return score(teachers, print, false);
	}

	/** A start where the honey is out of sight, on the floor, from a fixed scan of the arena; null if none. */
	static CameraPose hiddenStart(SightGrid absolute, BlockBox core, int[] honey, long seed) {
		java.util.SplittableRandom random = new java.util.SplittableRandom(seed);
		for (int attempt = 0; attempt < 400; attempt++) {
			int x = random.nextInt(core.minX() + 1, core.maxX());
			int z = random.nextInt(core.minZ() + 1, core.maxZ());
			int y = honey[1];
			while (y > core.minY() + 1 && !absolute.collides(x, y - 1, z)) {
				y--;
			}

			if (absolute.collides(x, y, z) || absolute.collides(x, y + 1, z) || !absolute.collides(x, y - 1, z)) {
				continue;
			}

			CameraPose pose = new CameraPose(x + 0.5, y, z + 0.5, (float) random.nextDouble(-180, 180), 0.0f);
			if (Math.hypot(x - honey[0], z - honey[2]) >= 4 && !inSight(absolute, pose, honey)) {
				return pose;
			}
		}

		return null;
	}

	static Score score(Supplier<Teacher> teachers, boolean print, boolean hidden) {
		return score(teachers, print, hidden, io.github.thedeadbolt.honeyfactory.config.ResolvedConfig.Target.FLOOR);
	}

	static Score score(Supplier<Teacher> teachers, boolean print, boolean hidden, io.github.thedeadbolt.honeyfactory.scene.IntRange height) {
		SceneSpec spec = SceneSpec.read(JsonFields.of(JsonFields.parseObject(LEVEL3)), "level3");
		int reached = 0;
		int scenes = 0;
		int bumped = 0;
		int ticks = 0;
		int neverSeen = 0;
		for (long seed : new long[] {778, 779}) {
			for (int run = 0; run < (hidden ? HIDDEN_STARTS : 1) * 10; run++) {
				int index = run % 10;
				ScenePreview preview;
				try {
					preview = ScenePreview.of(spec, height, seed, index);
				} catch (RuntimeException e) {
					continue;
				}

				int[] honey = preview.scene().plan().targetPosition(preview.arena());
				if (preview.viewpoint() == null || honey == null) {
					continue;
				}

				scenes++;
				SightGrid grid = SolidGrid.of(preview.scene().plan());
				BlockBox core = preview.arena().core();
				Absolute absolute = new Absolute(grid, core.min());
				TeacherContext context = new TeacherContext(grid, core, MotorLimits.DEFAULT, 50, 1.62, CAPTURE, 1.5, MIN_VISIBLE_DEGREES);
				Teacher teacher = teachers.get();
				teacher.reset(context);
				CameraPose start = hidden ? hiddenStart(absolute, core, honey, seed * 1000 + run) : preview.viewpoint().pose(preview.arena());
				if (start == null) {
					scenes--;
					continue;
				}

				BodySim body = new BodySim(absolute, start);
				SeenMap seen = new SeenMap(core, context.searchRangeBlocks());
				HoneyMemory memory = new HoneyMemory();
				boolean everSeen = false;
				java.util.EnumMap<io.github.thedeadbolt.honeyfactory.contract.TeacherMode, Integer> modes = new java.util.EnumMap<>(io.github.thedeadbolt.honeyfactory.contract.TeacherMode.class);
				int seenTicks = 0;
				int sceneBumps = 0;
				int tick = 1;
				boolean done = false;
				for (; tick <= TICKS; tick++) {
					boolean visible = inSight(absolute, body.pose(), honey);
					everSeen |= visible;
					seenTicks += visible ? 1 : 0;
					TeacherInput input = Perception.perceive(tick, body.pose(), body.senses(), honey, visible ? pixels(body.pose(), honey) : 0, context, seen, memory);
					if (TrackBehaviour.reached(input.pose(), honey, context)) {
						done = true;
						break;
					}

					Teacher.Decision decision = teacher.decide(input);
					if (print && ("" + seed + "/" + index).equals(System.getProperty("bench.trace")) && tick % 5 == 0) {
						System.out.printf("    t%d %s fwd %.2f turn %.1f at (%.2f, %.2f) yaw %.0f%n", tick, decision.mode(), decision.command().forward(), decision.command().turnRate(),
							body.pose().x(), body.pose().z(), body.pose().yawDegrees());
					}
					modes.merge(decision.mode(), 1, Integer::sum);
					body.step(decision.command());
					if (body.senses().bumped()) {
						bumped++;
						sceneBumps++;
						if (print && System.getProperty("bench.debug") != null) {
							double[] p = {body.pose().x(), body.pose().z()};
							System.out.printf("    bump t%d %s fwd %.2f turn %.1f at (%.2f, %.2f) honey %s dist %.1f%n", tick, decision.mode(), decision.command().forward(),
								decision.command().turnRate(), p[0], p[1], java.util.Arrays.toString(honey), Math.hypot(honey[0] + 0.5 - p[0], honey[2] + 0.5 - p[1]));
						}
					}
				}

				ticks += Math.min(tick, TICKS);
				reached += done ? 1 : 0;
				neverSeen += everSeen ? 0 : 1;
				if (print) {
					System.out.println("  seed " + seed + " scene " + index + ": " + (done ? "reached at " + tick : "missed") + (everSeen ? "" : ", never saw the honey") + ", bumped " + sceneBumps + ", seen " + seenTicks + " ticks, final distance "
						+ String.format("%.1f", Math.hypot(honey[0] + 0.5 - body.pose().x(), honey[2] + 0.5 - body.pose().z())) + ", honey y-feet " + (honey[1] - (int) Math.floor(body.pose().y())) + " " + modes);
				}
			}
		}

		return new Score(reached, scenes, bumped, ticks, neverSeen);
	}

	/**
	 * The pixels a fully visible block of honey covers: a one-block face spans about
	 * {@code 1 / d^2} steradians at {@code d} blocks from the eye, divided by a pixel's solid
	 * angle there. It stands in for the frame's count, so the minimum angle applies as in the game.
	 */
	static int pixels(CameraPose pose, int[] honey) {
		io.github.thedeadbolt.honeyfactory.capture.CameraFrame camera = io.github.thedeadbolt.honeyfactory.capture.CameraFrame.of(pose, 1.62);
		double[] centre = {honey[0] + 0.5, honey[1] + 0.5, honey[2] + 0.5};
		double[] eye = camera.eye();
		double squared = Math.pow(centre[0] - eye[0], 2) + Math.pow(centre[1] - eye[1], 2) + Math.pow(centre[2] - eye[2], 2);
		return (int) Math.round(1.0 / squared / CAPTURE.pixelSolidAngle(camera, centre));
	}

	@Test
	void bothTeachersFromStartsWhereTheHoneyIsHidden() {
		Score reactive = score(() -> new ReactiveTeacher(60), System.getProperty("bench.debug") != null, true);
		Score realizable = score(() -> new RealizableTeacher(60), false, true);
		System.out.println("hidden starts, reactive teacher: " + reactive);
		System.out.println("hidden starts, realizable (A*) teacher: " + realizable);
		assertTrue(reactive.reached() >= realizable.reached() * 8 / 10, "the reactive teacher finds hidden honey at least 80% as often as the A* teacher");
		assertTrue(reactive.bumped() < 0.03 * reactive.ticks(), "and rarely grinds against a wall: " + reactive);
	}

	/**
	 * Issue #42: the hybrid teacher (reactive steering, A* over the seen map when trapped) against
	 * both teachers. Its default searches by scanning and then walking to unsearched ground
	 * (wander 0); -1 only wanders. With the 2.5-degree rule on 2026-11-25, at 400 ticks: scan and
	 * search 18/19 and 53/57 hidden, wandering 19/19 and 54/57; at 200 ticks both found 40/57.
	 */
	@Test
	void theHybridTeacherMatchesTheReactiveTeacherAndRarelyGrinds() {
		for (int wander : new int[] {0, 30, 60, -1}) {
			System.out.println("hybrid wander " + wander + ": " + score(() -> new HybridTeacher(60, wander), false, false) + " | hidden " + score(() -> new HybridTeacher(60, wander), false, true));
		}

		Score hybrid = score(() -> new HybridTeacher(60), false, false);
		Score hybridHidden = score(() -> new HybridTeacher(60), false, true);
		Score reactive = score(() -> new ReactiveTeacher(60), false, false);
		Score reactiveHidden = score(() -> new ReactiveTeacher(60), false, true);
		assertTrue(hybrid.reached() >= reactive.reached() - 1, "hybrid " + hybrid + " vs reactive " + reactive);
		assertTrue(hybridHidden.reached() >= reactiveHidden.reached() - 2, "hidden: hybrid " + hybridHidden + " vs reactive " + reactiveHidden);
		assertTrue(hybrid.bumped() < 0.03 * hybrid.ticks() && hybridHidden.bumped() < 0.03 * hybridHidden.ticks(), "the hybrid rarely grinds");
	}

	@Test
	void bothTeachersOnTheEvaluationScenes() {
		Score reactive = score(() -> new ReactiveTeacher(60), true);
		Score realizable = score(() -> new RealizableTeacher(60), false);
		System.out.println("reactive teacher: " + reactive);
		System.out.println("realizable (A*) teacher: " + realizable);
		assertTrue(reactive.scenes() >= 15, "most evaluation scenes rebuild");
		assertTrue(reactive.reached() >= realizable.reached(), "the reactive teacher solves as many scenes as the A* teacher");
		assertTrue(reactive.bumped() < 0.03 * reactive.ticks(), "the reactive teacher rarely grinds against a wall: " + reactive);
	}

	/**
	 * Honey on the floor or raised 1 or 2 blocks on a column (its top 1 to 3 blocks up), so the
	 * fly looks up as well as down; higher would be out of reach even jumping.
	 */
	@Test
	void theReactiveTeacherReachesRaisedHoney() {
		io.github.thedeadbolt.honeyfactory.scene.IntRange raised = new io.github.thedeadbolt.honeyfactory.scene.IntRange(0, 2);
		Score reactive = score(() -> new ReactiveTeacher(60), System.getProperty("bench.debug") != null, false, raised);
		Score reactiveHidden = score(() -> new ReactiveTeacher(60), false, true, raised);
		Score realizable = score(() -> new RealizableTeacher(60), false, false, raised);
		System.out.println("raised honey, reactive teacher: " + reactive + " | hidden " + reactiveHidden);
		System.out.println("raised honey, realizable (A*) teacher: " + realizable);
		Score hybrid = score(() -> new HybridTeacher(60), false, false, raised);
		Score hybridHidden = score(() -> new HybridTeacher(60), false, true, raised);
		System.out.println("raised honey, hybrid teacher: " + hybrid + " | hidden " + hybridHidden);
		assertTrue(reactive.scenes() >= 15, "most raised scenes rebuild");
		assertTrue(reactive.reached() >= realizable.reached() - 1, "raised: reactive " + reactive + " vs A* " + realizable);
		assertTrue(reactive.bumped() < 0.03 * reactive.ticks(), "and rarely grinds: " + reactive);
	}
}
