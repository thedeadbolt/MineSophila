package io.github.thedeadbolt.honeyfactory.scene;

import io.github.thedeadbolt.honeyfactory.contract.Weather;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Named starting recipes, one per difficulty level, plus {@code level1b}: level 1 with a few
 * single blocks, some honey-coloured, so presence is not "anything on the floor" (dataset
 * bias 3). Level 1 alone is a stepping stone and says nothing about recognising honey.
 * Levels 1–4 stand on a platform whose floor and time of day are drawn per scene
 * ({@link #DAYLIGHT}) and differ in parts and sight rule. Level 5 copies a
 * natural source patch with its default settings, takes no parts, and draws each scene's
 * time from 1000–11000 ticks and its weather from clear and rain.
 *
 * <table>
 *   <tr><th>Preset</th><th>Parts</th><th>Sight rule</th></tr>
 *   <tr><td>{@code level1}</td><td>none</td><td>{@code any}</td></tr>
 *   <tr><td>{@code level1b}</td><td>{@code scattered_blocks} (2–5, at least 3 cells from the
 *       honey)</td><td>{@code any}</td></tr>
 *   <tr><td>{@code level2}</td><td>{@code clutter}, {@code near_lookalikes}</td><td>{@code all_clear}</td></tr>
 *   <tr><td>{@code level3}</td><td>{@code hiding_structure}, {@code background_structures},
 *       {@code scattered_blocks}, {@code near_lookalikes}, {@code decoy_structures}</td><td>{@code partly_hidden}</td></tr>
 *   <tr><td>{@code level4}</td><td>{@code constructed_setting}, {@code near_aim_blocks},
 *       {@code scattered_items}</td><td>{@code clear_and_obstructed}</td></tr>
 *   <tr><td>{@code level5}</td><td>none, on a {@code natural_patch} base</td><td>{@code some_clear}</td></tr>
 * </table>
 */
public final class ScenePresets {
	/**
	 * The platform levels' lighting: the time of day drawn per scene from mid-morning to
	 * mid-afternoon, clear (dataset bias 11). Their floor is drawn per scene too
	 * ({@link SceneBase.Platform#VARIED}).
	 */
	public static final Lighting DAYLIGHT = Lighting.of(new IntRange(3000, 9000), Weather.CLEAR);
	/** Daylight from early morning to late afternoon, clear or raining. */
	public static final Lighting LEVEL5_LIGHTING = Lighting.of(new IntRange(1000, 11000), Weather.CLEAR, Weather.RAIN);
	private static final Map<String, SceneSpec> PRESETS = new LinkedHashMap<>();

	static {
		add("level1", List.of(), SightRule.ANY);
		add("level1b", List.of(new ScatteredBlocksPart(new IntRange(2, 5), 3)), SightRule.ANY);
		// near_lookalikes: look-alikes beside the honey in half the scenes (dataset bias 4). It
		// comes last, so the earlier parts keep their draws (each part's stream is keyed by index).
		// decoy_structures: hiding structures round other cells too (dataset bias 5).
		add("level2", List.of(ClutterPart.DEFAULT, NearLookalikesPart.DEFAULT), SightRule.ALL_CLEAR);
		add("level3", List.of(HidingStructurePart.DEFAULT, BackgroundStructuresPart.DEFAULT, ScatteredBlocksPart.DEFAULT, NearLookalikesPart.DEFAULT,
			DecoyStructuresPart.DEFAULT), SightRule.PARTLY_HIDDEN);
		add("level4", List.of(ConstructedSettingPart.DEFAULT, NearAimBlocksPart.DEFAULT, ScatteredItemsPart.DEFAULT), SightRule.CLEAR_AND_OBSTRUCTED);
		PRESETS.put("level5", new SceneSpec("level5", SceneBase.NaturalTerrain.DEFAULT, List.of(), SightRule.SOME_CLEAR, LEVEL5_LIGHTING));
	}

	private ScenePresets() {
	}

	private static void add(String name, List<LayoutPart> parts, SightRule sight) {
		PRESETS.put(name, new SceneSpec(name, SceneBase.Platform.VARIED, parts, sight, DAYLIGHT));
	}

	public static Set<String> names() {
		return Set.copyOf(PRESETS.keySet());
	}

	/** The preset for a difficulty level, such as {@code level3}. */
	public static String forLevel(int difficulty) {
		return "level" + difficulty;
	}

	/** @throws IllegalArgumentException for an unknown name */
	public static SceneSpec spec(String name) {
		SceneSpec spec = PRESETS.get(name);
		if (spec == null) {
			throw new IllegalArgumentException("unknown preset '" + name + "'; expected one of " + PRESETS.keySet());
		}

		return spec;
	}
}
