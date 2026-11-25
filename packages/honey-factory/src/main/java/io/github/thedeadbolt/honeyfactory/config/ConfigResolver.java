package io.github.thedeadbolt.honeyfactory.config;

import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.capture.PanoramicProjection;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.contract.ClipSettings;
import io.github.thedeadbolt.honeyfactory.contract.ContractException;
import io.github.thedeadbolt.honeyfactory.contract.Ids;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;
import io.github.thedeadbolt.honeyfactory.contract.SplitGrouping;
import io.github.thedeadbolt.honeyfactory.contract.ViewpointAim;
import io.github.thedeadbolt.honeyfactory.contract.VisibilityRule;
import io.github.thedeadbolt.honeyfactory.scene.IntRange;
import io.github.thedeadbolt.honeyfactory.scene.SceneBase;
import io.github.thedeadbolt.honeyfactory.scene.ScenePresets;
import io.github.thedeadbolt.honeyfactory.scene.SceneSpec;
import io.github.thedeadbolt.honeyfactory.scene.SourcePatches;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.security.SecureRandom;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Validates generation input and applies the specification's defaults. Resolution reads
 * only the given JSON, so invalid input never touches the world or the filesystem; the one
 * exception is a missing seed, which is drawn at random and recorded in the result.
 *
 * <p>Input members, all optional unless noted:
 *
 * <pre>
 * dataset        name (required), difficulty (required, 1-5), seed (drawn at random when absent)
 * target         block_id, allowed_block_states, present_fraction, height_blocks (how far
 *                above the floor the honey may sit, default 0), support_block (its column;
 *                default: drawn per scene, and standing in honey-absent scenes too)
 * arena          width, length, height, margin (platform bases only)
 * viewpoints     count, distance_min_blocks, distance_max_blocks, aim (target_jitter or
 *                image_uniform), yaw_jitter_degrees, pitch_jitter_degrees (target_jitter
 *                only), attempts_per_viewpoint
 * scene          preset (default level&lt;difficulty&gt;), base, parts, sight, lighting; see
 *                {@link SceneSpec#read}. A natural_patch base groups splits by source region.
 * visibility     min_ratio, max_ratio (levels 3-5; defaults 0.2-0.8 for level 3, 0.1 minimum for 4-5),
 *                min_visible_pixels (default 0, no minimum)
 * capture        mode, width, height, cube_face_size (PANORAMA_310 only)
 * quotas         accepted_scenes, scene_attempts_per_accepted_scene
 * splits         train, validation, test
 * output         root (required, absolute), free_space_reserve_bytes, slice ({index, count,
 *                world}: generate only scene groups g with g % count == index, for one of
 *                several instances; see {@link ResolvedConfig.Slice})
 * clips          makes a motion-clip dataset (M12-2): frames_per_tick, clips_per_scene,
 *                attempts_per_clip, ticks {&lt;type&gt;}, approach_linger_ticks, mix {&lt;type&gt;},
 *                drift {rate, mean_ticks, max_turn_rate, max_forward, hazard_fraction}, teacher
 *                {min_visible_pixels, reacquire_ticks, reach_distance_blocks}, motor
 *                {max_turn_rate, max_turn_accel, max_pitch_rate, max_pitch_accel}, codec
 *                {name, crf}; defaults in {@link ClipSettings#defaults}. A clip dataset
 *                captures PANORAMA_310 by default, aims image_uniform, draws one start per
 *                clip (viewpoints.count is clips_per_scene) and defaults present_fraction to
 *                0.8, the target-absent scenes giving the no-honey clips.
 * </pre>
 */
public final class ConfigResolver {
	/** First-person standing eye height used for every viewpoint, in blocks. */
	public static final double EYE_HEIGHT_BLOCKS = 1.62;

	private static final Set<String> SECTIONS = Set.of(
		"dataset", "target", "arena", "viewpoints", "scene", "visibility", "capture", "quotas", "splits", "output", "clips"
	);
	private static final double SPLIT_SUM_TOLERANCE = 1e-9;
	private static final int MAX_ARENA_HEIGHT_WITH_MARGIN = 256;
	/** Default visibility-ratio bounds; see the M3 findings for the evidence. */
	private static final Double LEVEL3_MIN_RATIO = 0.2;
	private static final Double LEVEL3_MAX_RATIO = 0.8;
	private static final Double LEVEL4_5_MIN_RATIO = 0.1;
	/** Free space a run leaves on the output file system by default: 10 GiB. */
	public static final long DEFAULT_FREE_SPACE_RESERVE_BYTES = 10L << 30;

	private ConfigResolver() {
	}

	public static ResolvedConfig resolve(String json) {
		return resolve(JsonFields.parseObject(json));
	}

	/** @throws ContractException naming the first invalid setting */
	public static ResolvedConfig resolve(JsonObject input) {
		JsonFields root = JsonFields.of(input);
		root.rejectUnknown(SECTIONS);

		JsonFields dataset = root.object("dataset");
		dataset.rejectUnknown(Set.of("name", "seed", "difficulty"));
		String name = dataset.string("name");
		if (!Ids.isDatasetName(name)) {
			throw dataset.error("name", "must match " + Ids.DATASET_NAME.pattern());
		}

		long seed = dataset.has("seed") ? dataset.integer("seed", 0, SceneSeeds.MAX_SEED) : randomSeed();
		if (dataset.has("difficulty") && dataset.integer("difficulty", 0, Integer.MAX_VALUE) == 6) {
			throw dataset.error("difficulty", "level 6 (active search) is a separate extension and is not supported");
		}

		int difficulty = dataset.integer32("difficulty", 1, 5);

		ClipSettings clips = root.has("clips") ? clips(root.object("clips")) : null;
		ResolvedConfig.Target target = target(root.objectOrEmpty("target"));
		ResolvedConfig.Arena arena = arena(root.objectOrEmpty("arena"));
		ResolvedConfig.Viewpoints viewpoints = viewpoints(root.objectOrEmpty("viewpoints"), clips);
		SceneSpec scene = SceneSpec.read(root.objectOrEmpty("scene"), ScenePresets.forLevel(difficulty));
		boolean natural = scene.base() instanceof SceneBase.NaturalTerrain;
		if (natural && root.has("arena")) {
			throw root.error("arena", "applies to platform bases; a natural_patch base sets its own region");
		}
		ResolvedConfig.Visibility visibility = visibility(root.objectOrEmpty("visibility"), difficulty);
		ResolvedConfig.Capture capture = capture(root.objectOrEmpty("capture"), clips != null ? CaptureMode.PANORAMA_310 : CaptureMode.PERSPECTIVE_90);
		ResolvedConfig.Quotas quotas = quotas(root.objectOrEmpty("quotas"), target.presentFraction());
		ResolvedConfig.Splits splits = splits(root.objectOrEmpty("splits"), natural);
		if (scene.base() instanceof SceneBase.NaturalTerrain base && Math.ceilDiv(quotas.acceptedScenes(), base.scenesPerPatch()) > SourcePatches.maxPatches()) {
			throw root.error("scene", "needs more than " + SourcePatches.maxPatches() + " source patches; raise scenes_per_patch");
		}
		ResolvedConfig.Output output = output(root.object("output"));

		return new ResolvedConfig(name, difficulty, seed, target, arena, viewpoints, scene, visibility, capture, quotas, splits, output, clips);
	}

	/**
	 * Resolves a manifest's recorded configuration members again, as this build would, with
	 * {@code outputRoot} for the machine-specific output. The result's {@link ResolvedConfig#sha256()}
	 * equals the manifest's {@code resolved_config_sha256} only when this build resolves every
	 * setting and algorithm version the same way; callers must check that before relying on it.
	 *
	 * @throws ContractException if the members cannot be read as a configuration
	 */
	public static ResolvedConfig fromManifest(JsonObject configuration, Path outputRoot) {
		JsonFields recorded = JsonFields.of(configuration);
		JsonFields generator = recorded.object("generator");
		JsonFields target = recorded.object("target");
		JsonFields capture = recorded.object("capture");
		JsonFields viewpoints = capture.object("viewpoints");
		JsonFields visibility = generator.object("visibility");
		JsonFields ratios = recorded.object("splits").object("ratios");

		JsonObject input = new JsonObject();
		JsonObject dataset = new JsonObject();
		dataset.addProperty("name", generator.string("dataset_name"));
		dataset.addProperty("seed", generator.integer("seed", 0, SceneSeeds.MAX_SEED));
		dataset.addProperty("difficulty", recorded.integer32("difficulty", 1, 5));
		input.add("dataset", dataset);

		JsonObject targetInput = new JsonObject();
		targetInput.add("block_id", target.raw().get("block_id"));
		targetInput.add("allowed_block_states", target.raw().get("allowed_block_states"));
		targetInput.add("present_fraction", target.raw().get("present_fraction"));
		for (String member : List.of("height_blocks", "support_block")) {
			if (target.has(member)) {
				targetInput.add(member, target.raw().get(member));
			}
		}

		input.add("target", targetInput);

		JsonObject scene = generator.object("scene").raw().deepCopy();
		input.add("scene", scene);
		if (!"natural_patch".equals(generator.object("scene").object("base").string("type"))) {
			input.add("arena", generator.object("arena").raw().deepCopy());
		}

		JsonObject viewpointInput = viewpoints.raw().deepCopy();
		viewpointInput.remove("eye_height_blocks");
		input.add("viewpoints", viewpointInput);
		JsonObject visibilityInput = new JsonObject();
		if (recorded.integer32("difficulty", 1, 5) > 2) {
			visibilityInput.add("min_ratio", visibility.raw().get("min_ratio"));
			visibilityInput.add("max_ratio", visibility.raw().get("max_ratio"));
		}

		if (visibility.has("min_visible_pixels")) {
			visibilityInput.add("min_visible_pixels", visibility.raw().get("min_visible_pixels"));
		}

		if (!visibilityInput.isEmpty()) {
			input.add("visibility", visibilityInput);
		}

		JsonObject captureInput = new JsonObject();
		captureInput.add("mode", capture.raw().get("mode"));
		captureInput.add("width", capture.raw().get("width"));
		captureInput.add("height", capture.raw().get("height"));
		JsonObject projection = capture.object("projection").raw();
		if (projection.has("cube_face_size")) {
			captureInput.add("cube_face_size", projection.get("cube_face_size"));
		}
		input.add("capture", captureInput);

		int accepted = generator.integer32("accepted_scenes", 1, Ids.MAX_SCENES);
		int limit = generator.integer32("scene_attempt_limit", 1, Integer.MAX_VALUE);
		if (limit % accepted != 0) {
			throw generator.error("scene_attempt_limit", "is not a whole number of attempts per accepted scene");
		}
		JsonObject quotas = new JsonObject();
		quotas.addProperty("accepted_scenes", accepted);
		quotas.addProperty("scene_attempts_per_accepted_scene", limit / accepted);
		input.add("quotas", quotas);
		input.add("splits", ratios.raw().deepCopy());
		if (generator.has("clips")) {
			input.add("clips", generator.object("clips").raw().deepCopy());
		}

		JsonObject output = new JsonObject();
		output.addProperty("root", outputRoot.toAbsolutePath().toString());
		input.add("output", output);
		return resolve(input);
	}

	/** The highest a target may sit above the floor, in blocks: well under the arena height. */
	public static final int MAX_TARGET_HEIGHT = 6;

	private static ResolvedConfig.Target target(JsonFields target) {
		target.rejectUnknown(Set.of("block_id", "allowed_block_states", "present_fraction", "height_blocks", "support_block"));
		String blockId = target.string("block_id", "minecraft:honey_block");
		if (!Ids.NAMESPACED_ID.matcher(blockId).matches()) {
			throw target.error("block_id", "must be a namespaced block ID such as minecraft:honey_block");
		}

		List<String> states = target.has("allowed_block_states") ? target.strings("allowed_block_states") : List.of(blockId);
		if (states.isEmpty()) {
			throw target.error("allowed_block_states", "must list at least one block state");
		}

		for (String state : states) {
			if (!state.equals(blockId) && !state.startsWith(blockId + "[")) {
				throw target.error("allowed_block_states", "state '" + state + "' is not a state of " + blockId);
			}
		}

		IntRange height = IntRange.read(target, "height_blocks", 0, MAX_TARGET_HEIGHT, ResolvedConfig.Target.FLOOR);
		String support = target.has("support_block") ? target.string("support_block", "") : ResolvedConfig.Target.DEFAULT_SUPPORT;
		if (support != null && !Ids.NAMESPACED_ID.matcher(support).matches()) {
			throw target.error("support_block", "must be a namespaced block ID such as minecraft:oak_planks");
		}

		return new ResolvedConfig.Target(blockId, List.copyOf(states), target.decimal("present_fraction", 0.0, 1.0, 0.8), height, support);
	}

	private static ResolvedConfig.Arena arena(JsonFields arena) {
		arena.rejectUnknown(Set.of("width", "length", "height", "margin"));
		// At least two layers: the floor and the target standing on it.
		ResolvedConfig.Arena resolved = new ResolvedConfig.Arena(
			arena.integer32("width", 1, 256, 32),
			arena.integer32("length", 1, 256, 32),
			arena.integer32("height", 2, 256, 16),
			arena.integer32("margin", 0, 64, 4)
		);
		// The margin extends above the build height, and the owned region is 256 blocks tall.
		if (resolved.height() + resolved.margin() > MAX_ARENA_HEIGHT_WITH_MARGIN) {
			throw arena.error("height", "height plus margin must not exceed " + MAX_ARENA_HEIGHT_WITH_MARGIN + " blocks");
		}

		return resolved;
	}

	/** Viewpoints; a clip dataset draws one start per clip and aims image_uniform by default. */
	private static ResolvedConfig.Viewpoints viewpoints(JsonFields viewpoints, @Nullable ClipSettings clips) {
		viewpoints.rejectUnknown(Set.of(
			"count", "distance_min_blocks", "distance_max_blocks", "aim", "yaw_jitter_degrees", "pitch_jitter_degrees", "attempts_per_viewpoint"
		));
		double min = viewpoints.decimal("distance_min_blocks", 0.5, 512.0, 3.0);
		double max = viewpoints.decimal("distance_max_blocks", 0.5, 512.0, 16.0);
		if (min > max) {
			throw viewpoints.error("distance_min_blocks", "must not exceed distance_max_blocks (" + max + ")");
		}

		ViewpointAim aim = viewpoints.has("aim") ? viewpoints.enumValue("aim", ViewpointAim::fromJson) : clips != null ? ViewpointAim.IMAGE_UNIFORM : ViewpointAim.TARGET_JITTER;
		int count = viewpoints.integer32("count", 1, Ids.MAX_VIEWPOINTS, clips != null ? clips.clipsPerScene() : 8);
		if (clips != null && count != clips.clipsPerScene()) {
			throw viewpoints.error("count", "a clip dataset draws one start per clip; set clips.clips_per_scene (" + clips.clipsPerScene() + ") instead");
		}
		boolean jitter = aim == ViewpointAim.TARGET_JITTER;
		// The manifest records 0 for both, so a replayed configuration may name them.
		for (String name : List.of("yaw_jitter_degrees", "pitch_jitter_degrees")) {
			if (!jitter && viewpoints.has(name) && viewpoints.decimal(name, 0.0, 180.0, 0.0) != 0.0) {
				throw viewpoints.error(name, "must be 0 with aim image_uniform, which draws the target's image position instead");
			}
		}

		return new ResolvedConfig.Viewpoints(
			count,
			min,
			max,
			aim,
			jitter ? viewpoints.decimal("yaw_jitter_degrees", 0.0, 180.0, 15.0) : 0.0,
			jitter ? viewpoints.decimal("pitch_jitter_degrees", 0.0, 90.0, 10.0) : 0.0,
			viewpoints.integer32("attempts_per_viewpoint", 1, 10_000, 50),
			EYE_HEIGHT_BLOCKS
		);
	}

	/** The {@code clips} section over {@link ClipSettings#defaults}; nested objects merge member by member, {@code codec} is replaced whole. */
	private static ClipSettings clips(JsonFields clips) {
		JsonObject merged = ClipSettings.defaults().toJson();
		Set<String> known = new HashSet<>(merged.keySet());
		known.add(ClipSettings.STUDENT);
		known.add(ClipSettings.HIDDEN_START_DISTANCE);
		clips.rejectUnknown(known);
		for (String member : clips.raw().keySet()) {
			JsonObject defaults = merged.has(member) && merged.get(member).isJsonObject() ? merged.getAsJsonObject(member) : null;
			if (defaults != null && !member.equals("codec")) {
				JsonFields given = clips.object(member);
				Set<String> allowed = new HashSet<>(defaults.keySet());
				if (member.equals("teacher")) {
					allowed.add(ClipSettings.TEACHER_KIND);
				}

				given.rejectUnknown(allowed);
				given.raw().entrySet().forEach(entry -> defaults.add(entry.getKey(), entry.getValue()));
			} else {
				merged.add(member, clips.raw().get(member));
			}
		}

		return ClipSettings.fromJson(JsonFields.of(merged));
	}

	/** A seed for a configuration that names none; the resolved configuration records it. */
	private static long randomSeed() {
		return new SecureRandom().nextLong(SceneSeeds.MAX_SEED + 1);
	}

	private static ResolvedConfig.Visibility visibility(JsonFields visibility, int difficulty) {
		visibility.rejectUnknown(Set.of("min_ratio", "max_ratio", "min_visible_pixels"));
		int minPixels = visibility.integer32("min_visible_pixels", 0, Integer.MAX_VALUE, 0);
		if (difficulty <= 2) {
			if (visibility.has("min_ratio") || visibility.has("max_ratio")) {
				throw visibility.error(visibility.has("min_ratio") ? "min_ratio" : "max_ratio", "levels 1-2 require fully visible targets; ratio bounds do not apply");
			}

			return new ResolvedConfig.Visibility(VisibilityRule.FULLY_VISIBLE, null, null, minPixels);
		}

		// Initial defaults set from the M3 mask-gate evidence; null removes a bound.
		Double min = visibility.has("min_ratio") ? visibility.nullableDecimal("min_ratio", 0.0, 1.0) : difficulty == 3 ? LEVEL3_MIN_RATIO : LEVEL4_5_MIN_RATIO;
		Double max = visibility.has("max_ratio") ? visibility.nullableDecimal("max_ratio", 0.0, 1.0) : difficulty == 3 ? LEVEL3_MAX_RATIO : null;
		if (difficulty == 3) {
			// Partial visibility: both bounds are exclusive of 0 and 1.
			if (min != null && (min <= 0.0 || min >= 1.0)) {
				throw visibility.error("min_ratio", "level 3 bounds must lie strictly between 0 and 1");
			}

			if (max != null && (max <= 0.0 || max >= 1.0)) {
				throw visibility.error("max_ratio", "level 3 bounds must lie strictly between 0 and 1");
			}
		} else if (min != null && min <= 0.0) {
			throw visibility.error("min_ratio", "levels 4-5 require a visible target; use a bound above 0");
		}

		if (min != null && max != null && min >= max) {
			throw visibility.error("min_ratio", "must be below max_ratio (" + max + ")");
		}

		return new ResolvedConfig.Visibility(difficulty == 3 ? VisibilityRule.PARTIALLY_VISIBLE : VisibilityRule.AT_LEAST_PARTLY_VISIBLE, min, max, minPixels);
	}

	private static ResolvedConfig.Capture capture(JsonFields capture, CaptureMode defaultMode) {
		capture.rejectUnknown(Set.of("mode", "width", "height", "cube_face_size"));
		CaptureMode mode = capture.has("mode") ? capture.enumValue("mode", CaptureMode::fromJson) : defaultMode;
		boolean panorama = mode == CaptureMode.PANORAMA_310;
		int width = capture.integer32("width", 16, 16_384, panorama ? 2480 : 1280);
		int height = capture.integer32("height", 16, 16_384, 1280);
		Integer face = null;
		if (panorama) {
			face = capture.integer32("cube_face_size", PanoramicProjection.MIN_SIZE, PanoramicProjection.MAX_FACE_SIZE, 1024);
			if ((long) width * height > PanoramicProjection.MAX_PIXELS) {
				throw capture.error("width", "a panorama may have at most " + PanoramicProjection.MAX_PIXELS + " pixels, got " + width + "x" + height);
			}
		} else if (capture.has("cube_face_size")) {
			throw capture.error("cube_face_size", "applies only to PANORAMA_310");
		}

		return new ResolvedConfig.Capture(mode, width, height, face);
	}

	private static ResolvedConfig.Quotas quotas(JsonFields quotas, double presentFraction) {
		quotas.rejectUnknown(Set.of("accepted_scenes", "scene_attempts_per_accepted_scene"));
		int accepted = quotas.integer32("accepted_scenes", 1, Ids.MAX_SCENES, 1000);
		int attemptsPerScene = quotas.integer32("scene_attempts_per_accepted_scene", 1, 1000, 10);
		long attemptLimit = (long) accepted * attemptsPerScene;
		if (attemptLimit > Integer.MAX_VALUE) {
			throw quotas.error("scene_attempts_per_accepted_scene", "gives more than " + Integer.MAX_VALUE + " scene attempts");
		}

		// Exact quotas before generation: round half to even on the decimal fraction.
		int present = BigDecimal.valueOf(presentFraction).multiply(BigDecimal.valueOf(accepted)).setScale(0, RoundingMode.HALF_EVEN).intValueExact();
		return new ResolvedConfig.Quotas(accepted, present, accepted - present, (int) attemptLimit);
	}

	private static ResolvedConfig.Splits splits(JsonFields splits, boolean natural) {
		splits.rejectUnknown(Set.of("train", "validation", "test"));
		double train = splits.decimal("train", 0.0, 1.0, 0.8);
		double validation = splits.decimal("validation", 0.0, 1.0, 0.1);
		double test = splits.decimal("test", 0.0, 1.0, 0.1);
		if (Math.abs(train + validation + test - 1.0) > SPLIT_SUM_TOLERANCE) {
			throw splits.error("train", "train, validation and test must sum to 1, got " + (train + validation + test));
		}

		if (train <= 0.0) {
			throw splits.error("train", "must be above 0");
		}

		return new ResolvedConfig.Splits(train, validation, test, natural ? SplitGrouping.SOURCE_REGION : SplitGrouping.SCENE);
	}

	private static ResolvedConfig.Output output(JsonFields output) {
		output.rejectUnknown(Set.of("root", "free_space_reserve_bytes", "slice"));
		String root = output.string("root");
		Path path;
		try {
			path = Path.of(root);
		} catch (InvalidPathException e) {
			throw output.error("root", "is not a valid path: " + e.getMessage());
		}

		if (!path.isAbsolute()) {
			throw output.error("root", "must be an absolute path");
		}

		ResolvedConfig.Slice slice = null;
		if (output.has("slice")) {
			JsonFields fields = output.object("slice");
			fields.rejectUnknown(Set.of("index", "count", "world"));
			int count = (int) fields.integer("count", 1, ResolvedConfig.Slice.MAX_COUNT);
			int index = (int) fields.integer("index", 0, count - 1);
			slice = new ResolvedConfig.Slice(index, count, fields.has("world") ? fields.string("world") : null);
		}

		return new ResolvedConfig.Output(path.normalize(), output.integer("free_space_reserve_bytes", 0, Long.MAX_VALUE, DEFAULT_FREE_SPACE_RESERVE_BYTES), slice);
	}
}
