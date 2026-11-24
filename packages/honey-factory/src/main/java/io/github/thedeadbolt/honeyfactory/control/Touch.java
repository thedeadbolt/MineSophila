package io.github.thedeadbolt.honeyfactory.control;

import com.google.gson.JsonObject;
import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import org.jspecify.annotations.Nullable;

/** Which antennae touch a wall (ADR 0034): a sense, like contact. */
public record Touch(boolean left, boolean front, boolean right) {
	public static final Touch NONE = new Touch(false, false, false);

	public JsonObject toJson() {
		JsonObject json = new JsonObject();
		json.addProperty("left", this.left);
		json.addProperty("front", this.front);
		json.addProperty("right", this.right);
		return json;
	}

	/** Touch from {@code json}, or {@link #NONE} for senses recorded before touch existed. */
	public static Touch fromJson(@Nullable JsonFields json) {
		return json == null ? NONE : new Touch(json.bool("left"), json.bool("front"), json.bool("right"));
	}
}
