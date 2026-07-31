import pytest

from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info, validate_pp_info


def _pp():
    return PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))]
    )


def test_build_pp_info_roles():
    info0 = build_pp_info(_pp(), 0)
    info1 = build_pp_info(_pp(), 1)
    assert info0.is_first and not info0.is_last
    assert not info1.is_first and info1.is_last
    assert info0.num_local_layers == 14 and info1.num_local_layers == 14
    assert info0.gpu == 0 and info1.gpu == 1
    assert info0.prev_rank == -1 and info0.next_rank == 1
    assert info1.prev_rank == 0 and info1.next_rank == 2


def test_validate_ok():
    validate_pp_info(build_pp_info(_pp(), 0), 28)


def test_validate_noncontiguous():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 10)), PPStage(gpu=1, layer_range=(11, 28))])
    with pytest.raises(AssertionError, match="contiguous"):
        build_pp_info(pp, 0)


def test_validate_wrong_coverage():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 10)), PPStage(gpu=1, layer_range=(10, 20))])
    with pytest.raises(AssertionError, match="cover"):
        validate_pp_info(build_pp_info(pp, 0), 28)


def test_validate_dup_gpu():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=0, layer_range=(14, 28))])
    with pytest.raises(AssertionError, match="distinct"):
        build_pp_info(pp, 0)


def test_validate_empty_range():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 0)), PPStage(gpu=1, layer_range=(0, 28))])
    with pytest.raises(AssertionError, match="non-empty"):
        build_pp_info(pp, 0)
