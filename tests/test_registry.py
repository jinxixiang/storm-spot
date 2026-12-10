from storm_st import list_organs
from storm_st import registry


def test_eleven_organs():
    assert len(registry.ORGANS) == 11 and list_organs() == registry.ORGANS


def test_lung_and_breast_use_the_new_cohorts():
    assert registry.SOURCE_RUN["lung"] == "lung_steiner"
    assert registry.SOURCE_RUN["breast"] == "breast_coutant"
    assert registry.SOURCE_RUN["liver"] == "liver"


def test_check_rejects_unknown_names():
    registry.check("lung", "full")
    for organ, panel in (("skin", "full"), ("lung", "hvg2000")):
        try:
            registry.check(organ, panel)
        except ValueError as e:
            assert "lung" in str(e) or "hvg500" in str(e)
        else:
            raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
