package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.capture.CameraFrame;
import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.control.BodySenses;
import io.github.thedeadbolt.honeyfactory.environment.CameraPose;
import org.jspecify.annotations.Nullable;

/**
 * The one place that reads the honey's true position for the teacher. It passes the honey on
 * only when the observed frame showed at least the configured number of visible pixels and
 * its visible part spanned at least the configured angle ({@link #visibleDegrees}), so the
 * teacher cannot act on honey the fly could not have seen; it also updates the teacher's
 * memory and seen map from the same observation.
 *
 * <p>Dataset issue 13: 50 pixels of a 2480-pixel panorama is under one degree, while the
 * fly's ommatidia are about 5.4 degrees apart, so the pixel count alone let the teacher react
 * to honey the fly's eye could not resolve.
 */
public final class Perception {
	private Perception() {
	}

	/**
	 * What the teacher may know at {@code tick}, from the body's pose and senses after the
	 * previous tick and that tick's end frame.
	 *
	 * @param trueTarget the honey's cell in the scene, or null without honey
	 * @param visiblePixels the honey's visible pixels in the observed frame
	 */
	public static TeacherInput perceive(int tick, CameraPose pose, BodySenses senses, int @Nullable [] trueTarget, int visiblePixels, TeacherContext context, SeenMap seen,
		HoneyMemory memory) {
		seen.observe(pose, context.eyeHeight(), context.projection(), context.grid());
		int[] honey = trueTarget != null && visiblePixels >= context.minVisiblePixels()
			&& (context.minVisibleDegrees() <= 0.0 || visibleDegrees(visiblePixels, context, pose, trueTarget) >= context.minVisibleDegrees()) ? trueTarget.clone() : null;
		if (honey != null) {
			memory.sawAt(honey, tick);
		}

		return new TeacherInput(tick, pose, senses, honey, seen, memory);
	}

	/**
	 * The angle the honey's visible part spans, in degrees: the side of a square with the
	 * solid angle of {@code visiblePixels} pixels where the honey's centre appears. NaN when
	 * the camera cannot show the honey's centre.
	 */
	public static double visibleDegrees(int visiblePixels, TeacherContext context, CameraPose pose, int[] target) {
		return visibleDegrees(visiblePixels, context.projection(), context.eyeHeight(), pose, target);
	}

	/** {@link #visibleDegrees(int, TeacherContext, CameraPose, int[])} through {@code projection} from a body at {@code pose}. */
	public static double visibleDegrees(int visiblePixels, CaptureProjection projection, double eyeHeight, CameraPose pose, int[] target) {
		double[] centre = {target[0] + 0.5, target[1] + 0.5, target[2] + 0.5};
		double pixel = projection.pixelSolidAngle(CameraFrame.of(pose, eyeHeight), centre);
		return Math.toDegrees(Math.sqrt(visiblePixels * pixel));
	}
}
