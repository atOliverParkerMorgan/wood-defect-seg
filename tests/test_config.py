from wood_seg import config


def test_class_map():
    assert config.NUM_CLASSES == 7
    assert config.CLASS_NAMES[0] == "Background"
    assert config.CLASS_NAMES[6] == "Insect damage"
    assert config.RARE_LABEL_IDX == 6
    assert len(config.CLASS_COLORS) == 7


def test_labels_dict_has_background_zero():
    assert config.LABELS["background"] == 0
    assert set(config.LABELS.values()) == set(range(7))


def test_load_settings_defaults():
    s = config.load_settings()
    assert s.loss.skel_enabled is True          # proven terms on by default
    assert s.loss.boundary_enabled is False      # experimental terms off by default
    assert s.loss.blob_enabled is False
    assert 0.0 < s.train.oversample_foreground_percent <= 1.0
