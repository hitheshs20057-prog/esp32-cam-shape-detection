import cv2
import numpy as np
import pytest

from detector import detect_shapes


def canvas():
    return np.full((400, 400, 3), 255, np.uint8)


def polygon(points):
    img = canvas()
    cv2.fillPoly(img, [np.array(points, np.int32)], (40, 40, 40))
    return img


def circle():
    img = canvas()
    cv2.circle(img, (200, 200), 90, (40, 40, 40), -1)
    return img


@pytest.mark.parametrize("image, expected", [
    (polygon([(200, 80), (80, 300), (320, 300)]), "Triangle"),
    (polygon([(100, 100), (300, 100), (300, 300), (100, 300)]), "Square"),
    (polygon([(200, 60), (340, 200), (200, 340), (60, 200)]), "Square"),
    (polygon([(60, 140), (340, 140), (340, 260), (60, 260)]), "Rectangle"),
    (circle(), "Circle"),
])
def test_single_shape(image, expected):
    assert detect_shapes(image)[1] == [expected]


def test_blank_frame_and_small_noise():
    img = canvas()
    cv2.circle(img, (50, 50), 5, (0, 0, 0), -1)
    assert detect_shapes(img)[1] == []


def test_input_frame_is_not_modified():
    img = circle()
    before = img.copy()
    detect_shapes(img)
    assert np.array_equal(img, before)
