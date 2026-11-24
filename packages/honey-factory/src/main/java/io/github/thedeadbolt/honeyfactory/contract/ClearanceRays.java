package io.github.thedeadbolt.honeyfactory.contract;

import com.google.gson.JsonObject;

/**
 * Wall and drop distances along nine rays off the body's yaw (ADR 0034), in blocks from the
 * body's surface, at most {@value #MAX_BLOCKS}. Privileged truth: labels and scoring only.
 */
public record ClearanceRays(double[] wallBlocks, double[] dropBlocks) {
	public static final double[] OFFSETS_DEGREES = {-80, -60, -40, -20, 0, 20, 40, 60, 80};
	public static final double MAX_BLOCKS = 6.0;

	public ClearanceRays {
		if (wallBlocks.length != OFFSETS_DEGREES.length || dropBlocks.length != OFFSETS_DEGREES.length) {
			throw new IllegalArgumentException("clearance needs one wall and one drop distance per ray");
		}
	}

	public JsonObject toJson() {
		JsonObject json = new JsonObject();
		json.add("yaw_offsets_degrees", JsonWrite.array(OFFSETS_DEGREES));
		json.add("wall_blocks", JsonWrite.array(this.wallBlocks));
		json.add("drop_blocks", JsonWrite.array(this.dropBlocks));
		return json;
	}

	public static ClearanceRays fromJson(JsonFields json) {
		double[] offsets = json.decimals("yaw_offsets_degrees", OFFSETS_DEGREES.length);
		for (int ray = 0; ray < offsets.length; ray++) {
			if (offsets[ray] != OFFSETS_DEGREES[ray]) {
				throw json.error("yaw_offsets_degrees", "must be " + java.util.Arrays.toString(OFFSETS_DEGREES));
			}
		}

		double[] walls = json.decimals("wall_blocks", OFFSETS_DEGREES.length);
		double[] drops = json.decimals("drop_blocks", OFFSETS_DEGREES.length);
		for (double value : walls) {
			if (!(value >= 0.0 && value <= MAX_BLOCKS)) {
				throw json.error("wall_blocks", "must lie in [0, " + MAX_BLOCKS + "]");
			}
		}

		for (double value : drops) {
			if (!(value >= 0.0 && value <= MAX_BLOCKS)) {
				throw json.error("drop_blocks", "must lie in [0, " + MAX_BLOCKS + "]");
			}
		}

		return new ClearanceRays(walls, drops);
	}
}
