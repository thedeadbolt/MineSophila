package io.github.thedeadbolt.honeyfactory.config;

import io.github.thedeadbolt.honeyfactory.scene.IntRange;
import com.google.gson.JsonArray;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;
import io.github.thedeadbolt.honeyfactory.capture.CaptureProjection;
import io.github.thedeadbolt.honeyfactory.contract.Algorithms;
import io.github.thedeadbolt.honeyfactory.contract.CanonicalJson;
import io.github.thedeadbolt.honeyfactory.contract.CaptureMode;
import io.github.thedeadbolt.honeyfactory.contract.ClipSettings;
import io.github.thedeadbolt.honeyfactory.contract.DatasetKind;
import io.github.thedeadbolt.honeyfactory.contract.Ids;
import io.github.thedeadbolt.honeyfactory.contract.MaskStatistics;
import io.github.thedeadbolt.honeyfactory.contract.SplitGrouping;
import io.github.thedeadbolt.honeyfactory.contract.ViewpointAim;
import io.github.thedeadbolt.honeyfactory.contract.VisibilityRule;
import io.github.thedeadbolt.honeyfactory.scene.SceneSpec;
import java.nio.file.Path;
import java.util.List;
import org.jspecify.annotations.Nullable;

/**
 * Immutable, validated generation and capture configuration with every default applied.
 * Create it with {@link ConfigResolver}.
 *
 * <p>{@link #toJson()} is the canonical resolved configuration: the manifest's
 * {@code difficulty}, {@code target}, {@code generator}, {@code capture} and
 * {@code splits} members, without final split counts. Its JCS SHA-256 is the
 * resolved-configuration hash. The machine-specific output settings are excluded.
 */
public record ResolvedConfig(
	String datasetName,
	int difficulty,
	long seed,
	Target target,
	Arena arena,
	Viewpoints viewpoints,
	SceneSpec scene,
	Visibility visibility,
	Capture capture,
	Quotas quotas,
	Splits splits,
	Output output,
	@Nullable ClipSettings clips
) {
	/** A still-dataset configuration. */
	public ResolvedConfig(String datasetName, int difficulty, long seed, Target target, Arena arena, Viewpoints viewpoints, SceneSpec scene, Visibility visibility, Capture capture,
		Quotas quotas, Splits splits, Output output) {
		this(datasetName, difficulty, seed, target, arena, viewpoints, scene, visibility, capture, quotas, splits, output, null);
	}

	/** Stills, or motion clips when the configuration has clip settings (M12-2). */
	public DatasetKind kind() {
		return this.clips == null ? DatasetKind.STILLS : DatasetKind.CLIPS;
	}

	/**
	 * The target block. {@code heightBlocks} is how far above the floor the honey may sit, on a
	 * column of {@code supportBlock}, or of a material drawn per scene from
	 * {@link io.github.thedeadbolt.honeyfactory.scene.BlockPalettes#SUPPORTS} when it is null
	 * (the default); {@code [0, 0]}, the default, keeps it on the floor.
	 */
	public record Target(String blockId, List<String> allowedBlockStates, double presentFraction, IntRange heightBlocks, @Nullable String supportBlock) {
		public static final IntRange FLOOR = IntRange.of(0);
		/** No fixed support: each scene draws its column's material (dataset bias 2). */
		public static final @Nullable String DEFAULT_SUPPORT = null;

		public Target(String blockId, List<String> allowedBlockStates, double presentFraction) {
			this(blockId, allowedBlockStates, presentFraction, FLOOR, DEFAULT_SUPPORT);
		}

		/** Whether the honey may sit above the floor. */
		public boolean raised() {
			return this.heightBlocks.max() > 0;
		}
	}

	public record Arena(int width, int length, int height, int margin) {
	}

	public record Viewpoints(
		int count,
		double distanceMinBlocks,
		double distanceMaxBlocks,
		ViewpointAim aim,
		double yawJitterDegrees,
		double pitchJitterDegrees,
		int attemptsPerViewpoint,
		double eyeHeightBlocks
	) {
	}

	/**
	 * The selected level's visibility rule; ratio bounds are inclusive and null where
	 * unbounded. A present target must also show at least {@code minVisiblePixels} visible
	 * pixels; 0 sets no minimum.
	 */
	public record Visibility(VisibilityRule rule, @Nullable Double minRatio, @Nullable Double maxRatio, int minVisiblePixels) {
		public Visibility(VisibilityRule rule, @Nullable Double minRatio, @Nullable Double maxRatio) {
			this(rule, minRatio, maxRatio, 0);
		}
	}

	/** {@code cubeFaceSize} is set only for {@link CaptureMode#PANORAMA_310}. */
	public record Capture(CaptureMode mode, int width, int height, @Nullable Integer cubeFaceSize) {
	}

	public record Quotas(int acceptedScenes, int targetPresentScenes, int targetAbsentScenes, int sceneAttemptLimit) {
	}

	public record Splits(double train, double validation, double test, SplitGrouping grouping) {
	}

	/**
	 * Where datasets are written and the free space a run keeps there; neither affects the
	 * generated data, so neither enters the resolved configuration.
	 */
	/** Where and how the dataset is written; machine-specific, so outside the configuration hash. */
	public record Output(Path root, long freeSpaceReserveBytes, @Nullable Slice slice) {
	}

	/**
	 * One of {@code count} instances generating a dataset together (M12-1): this one
	 * generates the scene slots whose group, the scene index or on a natural base the
	 * source patch, is {@code index} modulo {@code count}. {@code world} names the world it
	 * generates in, for replay.
	 */
	public record Slice(int index, int count, @Nullable String world) {
		public static final int MAX_COUNT = 64;

		public boolean holds(int group) {
			return group % this.count == this.index;
		}
	}

	public Path outputRoot() {
		return this.output.root();
	}

	/** The projection of the configured capture mode and size. */
	public CaptureProjection projection() {
		return CaptureProjection.of(this.capture.mode(), this.capture.width(), this.capture.height(), this.capture.cubeFaceSize());
	}

	public String sha256() {
		return CanonicalJson.sha256(toJson());
	}

	public String datasetId() {
		return Ids.datasetId(this.datasetName, sha256());
	}

	public JsonObject toJson() {
		JsonObject json = new JsonObject();
		json.addProperty("difficulty", this.difficulty);
		json.add("target", targetJson());
		json.add("generator", generatorJson());
		json.add("capture", captureJson());
		json.add("splits", splitsJson());
		return json;
	}

	private JsonObject targetJson() {
		JsonObject target = new JsonObject();
		target.addProperty("block_id", this.target.blockId());
		JsonArray states = new JsonArray();
		this.target.allowedBlockStates().forEach(states::add);
		target.add("allowed_block_states", states);
		target.addProperty("present_fraction", this.target.presentFraction());
		if (this.target.raised()) {
			target.add("height_blocks", this.target.heightBlocks().toJson());
			if (this.target.supportBlock() != null) {
				target.addProperty("support_block", this.target.supportBlock());
			}
		}

		target.addProperty("target_present_scenes", this.quotas.targetPresentScenes());
		target.addProperty("target_absent_scenes", this.quotas.targetAbsentScenes());
		return target;
	}

	private JsonObject generatorJson() {
		JsonObject generator = new JsonObject();
		generator.addProperty("dataset_name", this.datasetName);
		generator.addProperty("seed", this.seed);
		generator.addProperty("accepted_scenes", this.quotas.acceptedScenes());
		generator.addProperty("scene_attempt_limit", this.quotas.sceneAttemptLimit());
		JsonObject arena = new JsonObject();
		arena.addProperty("width", this.arena.width());
		arena.addProperty("length", this.arena.length());
		arena.addProperty("height", this.arena.height());
		arena.addProperty("margin", this.arena.margin());
		generator.add("arena", arena);
		generator.add("scene", this.scene.toJson());

		JsonObject visibility = new JsonObject();
		visibility.addProperty("rule", this.visibility.rule().jsonName());
		visibility.add("min_ratio", this.visibility.minRatio() == null ? JsonNull.INSTANCE : new JsonPrimitive(this.visibility.minRatio()));
		visibility.add("max_ratio", this.visibility.maxRatio() == null ? JsonNull.INSTANCE : new JsonPrimitive(this.visibility.maxRatio()));
		// Recorded only when set, so configurations from before it keep their hash.
		if (this.visibility.minVisiblePixels() > 0) {
			visibility.addProperty("min_visible_pixels", this.visibility.minVisiblePixels());
		}
		generator.add("visibility", visibility);
		JsonObject algorithms = new JsonObject();
		algorithms.addProperty("config_hash", Algorithms.CONFIG_HASH);
		algorithms.addProperty("seeds", Algorithms.SEEDS);
		algorithms.addProperty("ids", Algorithms.IDS);
		algorithms.addProperty("scene_slots", Algorithms.SCENE_SLOTS);
		algorithms.addProperty("layout", Algorithms.LAYOUT);
		algorithms.addProperty("scene_generator", Algorithms.sceneGenerator(this.difficulty));
		generator.add("algorithms", algorithms);
		if (this.clips != null) {
			generator.add("clips", this.clips.toJson());
		}

		return generator;
	}

	private JsonObject captureJson() {
		JsonObject capture = new JsonObject();
		capture.addProperty("mode", this.capture.mode().name());
		capture.addProperty("width", this.capture.width());
		capture.addProperty("height", this.capture.height());
		capture.add("projection", projectionJson());
		JsonObject mask = new JsonObject();
		mask.addProperty("encoding", MaskStatistics.ENCODING);
		mask.addProperty("meaning", MaskStatistics.MEANING);
		mask.addProperty("positive_value", 255);
		mask.addProperty("negative_value", 0);
		capture.add("mask", mask);
		JsonObject viewpoints = new JsonObject();
		viewpoints.addProperty("count", this.viewpoints.count());
		viewpoints.addProperty("distance_min_blocks", this.viewpoints.distanceMinBlocks());
		viewpoints.addProperty("distance_max_blocks", this.viewpoints.distanceMaxBlocks());
		// Recorded only when not the default, so configurations from before it keep their hash.
		if (this.viewpoints.aim() != ViewpointAim.TARGET_JITTER) {
			viewpoints.addProperty("aim", this.viewpoints.aim().jsonName());
		}

		viewpoints.addProperty("yaw_jitter_degrees", this.viewpoints.yawJitterDegrees());
		viewpoints.addProperty("pitch_jitter_degrees", this.viewpoints.pitchJitterDegrees());
		viewpoints.addProperty("attempts_per_viewpoint", this.viewpoints.attemptsPerViewpoint());
		viewpoints.addProperty("eye_height_blocks", this.viewpoints.eyeHeightBlocks());
		capture.add("viewpoints", viewpoints);
		capture.add("augmentations", new JsonArray());
		return capture;
	}

	private JsonObject projectionJson() {
		JsonObject projection = projection().metadata();
		projection.addProperty("pixel_centre", "half-pixel");
		return projection;
	}

	private JsonObject splitsJson() {
		JsonObject splits = new JsonObject();
		JsonObject ratios = new JsonObject();
		ratios.addProperty("train", this.splits.train());
		ratios.addProperty("validation", this.splits.validation());
		ratios.addProperty("test", this.splits.test());
		splits.add("ratios", ratios);
		splits.addProperty("grouping", this.splits.grouping().jsonName());
		splits.addProperty("algorithm", Algorithms.slotsFor(this.splits.grouping()));
		return splits;
	}
}
