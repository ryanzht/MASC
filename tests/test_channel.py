import numpy as np
import pytest

from masc import Channel, polar


@pytest.mark.parametrize("q", [-512, -257, -256, -255, -1, 0, 1, 255, 256, 511])
@pytest.mark.parametrize("k", [0, 3, 8])
def test_signed_integer_margin(q, k):
    x = q / 10000
    reading = Channel(np.array([1, 0]), k).read([x, np.sqrt(1 - x * x)])
    assert reading.quantized == q
    assert reading.bit == (q >> k) & 1
    nearest = min(abs(z - q) for z in range(q - 256, q + 257) if (z >> k) & 1 != reading.bit)
    assert reading.margin == nearest


def test_ties_round_to_even():
    channel = Channel(np.array([1, 0]))
    for x in [0.03125, -0.03125, 0.09375, -0.09375]:
        result = channel.read([x, np.sqrt(1 - x * x)])
        assert result.quantized == round(10000 * x)


def test_seed_and_explicit_direction():
    projection = np.random.default_rng(42).standard_normal(1024)
    assert Channel(42).read(projection).quantized == 10000
    assert Channel(projection).read(-projection).quantized == -10000
    for x in [np.zeros(1024), [np.nan] * 1024, [1, 2]]:
        with pytest.raises(ValueError):
            Channel(42).read(x)
    for k in [True, -1, 1.5, 9]:
        with pytest.raises(ValueError):
            Channel(42, k)


def test_polar_reference_vector():
    bits = "10011110"
    wire = "1001011001101001" * 4 + "0110100110010110" * 4
    assert polar.encode(bits) == wire
    noisy = (
        "1001011001101101101101111010000110010110111010011101011001001001"
        "0010110000111110011001011101011001111001110101100110100110010110"
    )
    assert polar.decode(noisy, 8) == bits
    with pytest.raises(ValueError):
        polar.decode(wire[:-1], 8)


@pytest.mark.parametrize("size", [1, 8, 16, 32, 76, 127])
def test_polar_round_trip(size):
    message = ("10011110" * 16)[:size]
    assert polar.decode(polar.encode(message), size) == message
