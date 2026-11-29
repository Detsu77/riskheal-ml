from riskheal.streams.synthetic import make_sea_stream


def test_drift_points_are_where_we_put_them():
    stream = make_sea_stream([8, 9, 7, 9.5], 2000)
    assert stream.drift_points == [2000, 4000, 6000]


def test_stream_has_right_shape():
    stream = make_sea_stream([8, 9, 7, 9.5], 2000)
    assert stream.X.shape == (8000, 3)

def test_no_drift_when_theta_repeats():
    stream = make_sea_stream([8, 8], 1000)
    assert stream.drift_points == []