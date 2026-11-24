package io.github.thedeadbolt.honeyfactory.teacher;

import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Honey on a support column (target.height_blocks): the teacher still reaches it, looking up at it. */
class RaisedHoneyTeacherTest {
	private static final CaptureProjection PANORAMA = CaptureProjection.of(CaptureMode.PANORAMA_310, 248, 128, 64);

	@ParameterizedTest
	@ValueSource(ints = {1, 2, 3})
	void theTeacherReachesRaisedHoneyAndLooksUpAtIt(int height) {
		Grids grid = new Grids(33, 8, 33);
		int[] honey = {16, 1 + height, 26};
		grid.wall(16, 26, 1 + height);
		TeacherContext context = new TeacherContext(grid, grid.core, MotorLimits.DEFAULT, 50, 1.62, PANORAMA, 1.5);
		RealizableTeacher teacher = new RealizableTeacher(60);
		teacher.reset(context);
		SeenMap seen = new SeenMap(grid.core);
		HoneyMemory memory = new HoneyMemory();
		BodySim body = new BodySim(grid, new CameraPose(16.5, 1.0, 8.5, 0.0f, 0.0f));
		double lowestPitch = 0.0;
		boolean reached = false;
		for (int tick = 1; tick <= 200 && !reached; tick++) {
			TeacherInput input = Perception.perceive(tick, body.pose(), body.senses(), honey, 1000, context, seen, memory);
			reached = TrackBehaviour.reached(input.pose(), honey, context);
			Teacher.Decision decision = teacher.decide(input);
			body.step(decision.command());
			lowestPitch = Math.min(lowestPitch, body.pose().pitchDegrees());
		}

		assertTrue(reached, "reached honey " + height + " blocks up");
		if (height >= 2) {
			assertTrue(lowestPitch < -10.0, "looked up at it (pitch " + lowestPitch + ")");
		}
	}
}
