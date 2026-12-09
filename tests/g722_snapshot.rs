//! Mode-1 regression cases on generated inputs. Expected bytes and samples
//! were obtained independently with the ITU-T G.191 G.722 reference codec.

use audio_codec::g722::{G722Decoder, G722Encoder};
use audio_codec::{Decoder, Encoder};

fn signal() -> Vec<i16> {
    (0..320)
        .map(|i| ((((i * 97) % 512) as i32 - 256) * 100) as i16)
        .collect()
}

#[test]
fn g722_encode_is_bit_exact() {
    let mut enc = G722Encoder::new();
    let mut out = vec![0u8; 1024];
    let n = enc.encode_into(&signal(), &mut out).unwrap();
    let hex: String = out[..n].iter().map(|b| format!("{b:02x}")).collect();
    println!("G722_HEX n={n} {hex}");
    assert_eq!(n, 160);
    assert_eq!(
        hex,
        "2484208420848425b38d2308ae9d0625ad90230aadbc882a07902310ecb5cd2a099623196ab0d2280a7896c7f1a953260e719b49eba5dc23176cbdce320ace253e6ab0542a0b5b90c8f5a955271071974af4a67f24116d9f4f3b09cc283e6bb3572f0dd4252fe6ab7b261172954bfda87f26116c98d03f08cc2a3b6bbd52740acf2b3167b05e2a10759049dcaa7827106d984df5a67024136abad779098e2b74"
    );
}

#[test]
fn decoder_starts_with_the_mode1_step_sizes() {
    let codes = [4, 132, 35, 194, 88, 17, 255, 32, 89, 12, 175, 9];
    let mut pcm = [0; 24];
    let n = G722Decoder::new().decode_into(&codes, &mut pcm).unwrap();
    assert_eq!(
        &pcm[..n],
        &[
            -1, 0, 0, -1, 0, -1, -2, 3, 1, -10, -2, -5, -89, -183, -61, 193, 266, 71, -85, -144,
            -145, -202, -293, -230
        ]
    );
}

#[test]
fn transmit_limits_apply_to_full_and_zero_padded_pairs() {
    // At these pairs a full-scale square wave exceeds the low-band limit.
    // Alternating the polarity on odd samples exercises the high band.
    for (high_band, pair, expected) in [(false, 26, 0x25), (true, 242, 0x58)] {
        let samples: Vec<i16> = (0..2 * (pair + 1))
            .map(|i| {
                let positive = (i % 96 < 48) ^ (high_band && i % 2 == 1);
                if positive { i16::MAX } else { i16::MIN }
            })
            .collect();
        for n in [samples.len(), samples.len() - 1] {
            let mut out = vec![0; pair + 1];
            let count = G722Encoder::new()
                .encode_into(&samples[..n], &mut out)
                .unwrap();
            assert_eq!(count, pair + 1);
            assert_eq!(out[pair], expected, "high_band={high_band}, samples={n}");
        }
    }
}
