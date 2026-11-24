package io.github.thedeadbolt.honeyfactory.teacher;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.control.MotorCommand;
import io.github.thedeadbolt.honeyfactory.control.MotorLimits;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.junit.jupiter.api.Test;

/** The live teacher decides as the clip generator's teacher does, from observed steps, whoever drives. */
class LiveTeacherTest {
	private static final CaptureProjection PANORAMA = CaptureProjection.of(CaptureMode.PANORAMA_310, 248, 128, 64);

	@Test
	void labelsTheStatesAnotherDriverReachesExactlyAsTheGeneratorsTeacher() {
		Grids grid = new Grids(33, 6, 33);
		int[] honey = {16, 1, 26};
		grid.wall(16, 20, 1);
		TeacherContext context = new TeacherContext(grid, grid.core, MotorLimits.DEFAULT, 50, 1.62, PANORAMA, 1.5);
		RealizableTeacher reference = new RealizableTeacher(60);
		reference.reset(context);
		SeenMap seen = new SeenMap(grid.core);
		HoneyMemory memory = new HoneyMemory();
		LiveTeacher live = new LiveTeacher(grid, grid.core, honey, MotorLimits.DEFAULT, PANORAMA, 1.62);
		BodySim body = new BodySim(grid, new CameraPose(10.5, 1.0, 6.5, 30.0f, 0.0f));
		// A student that ignores the teacher: walks forward turning left; the teacher only labels.
		MotorCommand student = new MotorCommand(1.0, 0.0, -2.0, 0.0, false, 0);
		boolean differs = false;
		for (int tick = 1; tick <= 80; tick++) {
			int visible = tick % 7 < 4 ? 400 : 0;
			Teacher.Decision expected = reference.decide(Perception.perceive(tick, body.pose(), body.senses(), honey, visible, context, seen, memory));
			Teacher.Decision label = live.next(body.pose(), body.senses(), visible);
			assertEquals(expected.command(), label.command(), "tick " + tick);
			assertEquals(expected.mode(), label.mode(), "tick " + tick);
			assertEquals(expected.belief().source(), label.belief().source(), "tick " + tick);
			assertArrayEquals(expected.belief().position(), label.belief().position(), "tick " + tick);
			differs |= !label.command().equals(student);
			body.step(student);
		}

		assertTrue(differs, "the labels should disagree with a student that ignores them");
	}
}
