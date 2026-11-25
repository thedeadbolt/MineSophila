package io.github.thedeadbolt.honeyfactory.contract;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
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
}
