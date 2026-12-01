package io.github.thedeadbolt.honeyfactory.contract;

/**
 * Versioned names of the contract's deterministic algorithms, as recorded in a manifest's
 * {@code generator.algorithms}. The schema README defines each one exactly.
 */
public final class Algorithms {
	public static final String CONFIG_HASH = CanonicalJson.ALGORITHM;
	public static final String SEEDS = SceneSeeds.ALGORITHM;
	public static final String IDS = Ids.ALGORITHM;
	public static final String SCENE_SLOTS = "scene-slots-v1";
	/** Scene slots grouped by source patch. */
	public static final String PATCH_SLOTS = "patch-slots-v1";
	public static final String LAYOUT = BlockLayout.ALGORITHM;
	/**
	 * Scene generation from a recipe of base, layout parts, sight rule and lighting. v2 (the
	 * 2026-11-25 dataset-bias fixes, docs/records/issues/dataset-bias): support columns in honey-absent
	 * scenes in varied materials, look-alikes beside the honey, decoy hiding structures,
	 * structures that rise with raised honey, and per-scene floors and daylight. The version
	 * also keys every random stream, so v2 scenes differ from v1 for the same seeds.
	 */
	public static final String SCENE_RECIPE = "scene-recipe-v2";

	private Algorithms() {
	}

	/** The slot algorithm of a split grouping. */
	public static String slotsFor(SplitGrouping grouping) {
		return grouping == SplitGrouping.SCENE ? SCENE_SLOTS : PATCH_SLOTS;
	}

	/** The scene generator of every difficulty level. */
	public static String sceneGenerator(int difficulty) {
		return SCENE_RECIPE;
	}
}
