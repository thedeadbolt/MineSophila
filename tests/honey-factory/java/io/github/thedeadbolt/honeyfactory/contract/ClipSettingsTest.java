package io.github.thedeadbolt.honeyfactory.contract;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.google.gson.JsonObject;
import org.junit.jupiter.api.Test;

/** Dataset bias 7: hidden-start clips may draw their start farther from the honey. */
class ClipSettingsTest {
	@Test
	void hiddenStartDistancesAreOptionalAndRoundTrip() {
		JsonObject json = ClipSettings.defaults().toJson();
		assertFalse(json.has(ClipSettings.HIDDEN_START_DISTANCE), "absent by default: the viewpoints' range applies");
		assertNull(ClipSettings.fromJson(JsonFields.of(json)).hiddenStartDistanceBlocks());

		json.add(ClipSettings.HIDDEN_START_DISTANCE, JsonWrite.array(6.0, 24.0));
		ClipSettings settings = ClipSettings.fromJson(JsonFields.of(json));
		assertArrayEquals(new double[] {6.0, 24.0}, settings.hiddenStartDistanceBlocks());
		assertArrayEquals(new double[] {6.0, 24.0}, ClipSettings.fromJson(JsonFields.of(settings.toJson())).hiddenStartDistanceBlocks());

		json.add(ClipSettings.HIDDEN_START_DISTANCE, JsonWrite.array(24.0, 6.0));
		assertThrows(ContractException.class, () -> ClipSettings.fromJson(JsonFields.of(json)));
	}

	/** Dataset issue 13: the honey must span 2.5 degrees to count as seen; older datasets had no minimum. */
	@Test
	void theTeachersMinimumAngleDefaultsTo2_5DegreesAndOlderDatasetsHadNone() {
		ClipSettings defaults = ClipSettings.defaults();
		assertEquals(2.5, defaults.teacher().minVisibleDegrees());
		JsonObject json = defaults.toJson();
		assertEquals(2.5, json.getAsJsonObject("teacher").get(ClipSettings.MIN_VISIBLE_DEGREES).getAsDouble());
		assertEquals(2.5, ClipSettings.fromJson(JsonFields.of(json)).teacher().minVisibleDegrees());
		json.getAsJsonObject("teacher").remove(ClipSettings.MIN_VISIBLE_DEGREES);
		assertEquals(0.0, ClipSettings.fromJson(JsonFields.of(json)).teacher().minVisibleDegrees());
		json.getAsJsonObject("teacher").addProperty(ClipSettings.MIN_VISIBLE_DEGREES, 180.0);
		assertThrows(ContractException.class, () -> ClipSettings.fromJson(JsonFields.of(json)));
	}

	/** A no-honey clip lasts as long as a search clip, long enough to scan and then search the arena. */
	@Test
	void noHoneyClipsLastAsLongAsSearchClips() {
		assertEquals(ClipSettings.defaults().ticks(ClipType.SEARCH), ClipSettings.defaults().ticks(ClipType.NO_HONEY));
		assertEquals(400, ClipSettings.defaults().ticks(ClipType.NO_HONEY));
	}
}
