use super::*;
use crate::{Kernel, taps::fixed_taps_at};

/// Every kernel adds rows as the portable code does, for each number of rows
/// and with a tail past every vector width, on values at both ends.
#[test]
fn kernels_accumulate_as_the_portable_code_does() {
    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        match state % 7 {
            0 => i16::MIN,
            1 => i16::MAX,
            _ => (state >> 8) as i16,
        }
    };
    for kernel in Kernel::available() {
        for count in 1..=BATCH {
            for width in [1, 3, 7, 8, 9, 15, 16, 24, 31, 77, 210] {
                let rows: Vec<i16> = (0..count * width).map(|_| next()).collect();
                let weights: Vec<i16> = (0..count).map(|_| next()).collect();
                let before: Vec<i32> = (0..width).map(|_| i32::from(next()) << 14).collect();
                let (mut fast, mut plain) = (before.clone(), before);
                (kernel.passes().accumulate)(&rows, &weights, &mut fast);
                accumulate_scalar(&rows, &weights, &mut plain);
                assert_eq!(fast, plain, "{} {count} rows of {width}", kernel.name());
            }
        }
    }
}

/// However it holds them, a down stage gives each output row the sum of the
/// whole table's weights, in order, as soon as its window has come.
#[test]
fn every_plan_sums_the_whole_table() {
    let sample = |y: usize, x: usize| ((y * 7919 + x * 104_729) % 65_536) as i32 as u16 as i16;
    let mut plans = [0; 2];
    for (from, to) in [
        (1, 1),
        (5, 3),
        (7, 1),
        (9, 40),
        (40, 39),
        (40, 13),
        (41, 14),
        (60, 20),
        (40, 20),
        (160, 20),
        (225, 45),
        (100, 7),
        (203, 25),
        (157, 19),
        (300, 11),
        (1000, 3),
    ] {
        for (negate, width) in [(false, 3), (true, 3), (false, 90), (true, 90)] {
            let bits = 14 + i32::from(negate);
            let mut whole = Vec::new();
            let table = fixed_taps_at(from, to, false, bits, negate, Some(&mut whole)).unwrap();
            let one = if negate { -1 << bits } else { 1 << bits };
            let expected: Vec<Vec<i32>> = table
                .windows()
                .zip(&whole)
                .map(|((start, weights), &largest)| {
                    let sum = |x| {
                        let whole = i32::from(sample(start + usize::from(largest), x));
                        (start..)
                            .zip(weights)
                            .fold(whole.wrapping_mul(one), |sum, (y, &w)| {
                                sum.wrapping_add(i32::from(sample(y, x)) * i32::from(w))
                            })
                    };
                    (0..width).map(sum).collect()
                })
                .collect();
            let mut down = Down::new((from, to), width, bits, negate);
            match down.plan {
                Plan::Ring(_) => plans[0] += 1,
                Plan::Sums(_) => plans[1] += 1,
                Plan::One => {}
            }
            let mut rows = 0;
            for y in 0..from as usize {
                for (x, out) in down.slot().iter_mut().enumerate() {
                    *out = sample(y, x);
                }
                down.push(accumulate_scalar, |i, finished| {
                    assert_eq!(i, rows);
                    rows += 1;
                    if from != to {
                        assert_eq!(window(from, to, i).1, y + 1);
                    }
                    let sums: Vec<i32> = match finished {
                        Finished::Row(row) => row.iter().map(|&v| i32::from(v) * one).collect(),
                        Finished::Window {
                            ring,
                            rows,
                            weights,
                            whole,
                        } => (0..width)
                            .map(|x| {
                                let whole = whole.map_or(0, |r| i32::from(ring[r + x]));
                                rows.iter().zip(weights).fold(
                                    whole.wrapping_mul(one),
                                    |sum, (&r, &w)| {
                                        sum.wrapping_add(i32::from(ring[r + x]) * i32::from(w))
                                    },
                                )
                            })
                            .collect(),
                        Finished::Sums(sums) => sums.to_vec(),
                    };
                    assert_eq!(sums, expected[i], "{from} to {to}, row {i}");
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(rows, to as usize, "{from} to {to}");
        }
    }
    assert!(plans.iter().all(|&count| count > 4), "{plans:?}");
}
