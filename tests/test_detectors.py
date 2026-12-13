from alce.detectors.train import device_count_of


def test_device_count_of_single_and_multiple_gpus():
    assert device_count_of("0") == 1
    assert device_count_of("0,1") == 2
    assert device_count_of("0, 1, 2") == 3


def test_device_count_of_cpu_counts_as_one():
    assert device_count_of("cpu") == 1
    assert device_count_of("") == 1
