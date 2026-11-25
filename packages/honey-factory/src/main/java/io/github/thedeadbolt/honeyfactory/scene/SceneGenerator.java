package io.github.thedeadbolt.honeyfactory.scene;

import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;

/**
 * Builds the scenes of one difficulty level from seeds alone. Generators never touch the
 * world; the same inputs always give the same plans and viewpoints.
 */
public interface SceneGenerator {
	/** Versioned identity, recorded as {@code generator.algorithms.scene_generator}. */
	String version();

	/** The scene of one generation attempt, from that attempt's derived seeds. */
	GeneratedScene scene(SceneSeeds seeds, boolean targetPresent);

	/**
	 * Draw {@code attemptIndex} for viewpoint {@code viewpointIndex}. Draws are independent,
	 * so re-sampling one viewpoint never changes another.
	 */
	ViewpointCandidate viewpoint(GeneratedScene scene, int viewpointIndex, int attemptIndex);

	/**
	 * As {@link #viewpoint(GeneratedScene, int, int)}, judged by {@code sight} instead of the
	 * recipe's own rule: clip starts that need the honey hidden pass {@link SightRule#ANY}.
	 */
	ViewpointCandidate viewpoint(GeneratedScene scene, int viewpointIndex, int attemptIndex, SightRule sight);

	/**
	 * As {@link #viewpoint(GeneratedScene, int, int, SightRule)}, with the camera's distance
	 * from the aim drawn from {@code distanceRange} ({@code [min, max]} blocks) instead of the
	 * configured range when it is not null. Generators that place cameras otherwise ignore it.
	 */
	default ViewpointCandidate viewpoint(GeneratedScene scene, int viewpointIndex, int attemptIndex, SightRule sight, double @org.jspecify.annotations.Nullable [] distanceRange) {
		return viewpoint(scene, viewpointIndex, attemptIndex, sight);
	}
}
