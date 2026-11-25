package io.github.thedeadbolt.honeyfactory.teacher;

import io.github.thedeadbolt.honeyfactory.contract.ClipSettings;

/** The teacher a dataset's settings name. */
public final class Teachers {
	private Teachers() {
	}

	public static Teacher of(ClipSettings.Teacher settings) {
		return switch (settings.kind()) {
			case REALIZABLE -> new RealizableTeacher(settings.reacquireTicks());
			case REACTIVE -> new ReactiveTeacher(settings.reacquireTicks());
			case HYBRID -> new HybridTeacher(settings.reacquireTicks());
		};
	}
}
