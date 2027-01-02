/-!
  PowerControlAI.lean
  Lean blueprint for the deterministic control kernels: power grid
  frequency band, data-center cooling clamp, and traffic-signal
  conflict freedom. Simulation only; no safety certification.
  License: Apache 2.0
-/

namespace PowerControlAI

/-- Clamp a control output into [lo, hi]. -/
def clamp (lo hi x : Nat) : Nat :=
  max lo (min hi x)

theorem clamp_le_hi {lo hi x : Nat} (h : lo ≤ hi) :
    clamp lo hi x ≤ hi := by
  unfold clamp
  omega

theorem lo_le_clamp (lo hi x : Nat) : lo ≤ clamp lo hi x := by
  unfold clamp
  omega

theorem clamp_idempotent (lo hi x : Nat) :
    clamp lo hi (clamp lo hi x) = clamp lo hi x := by
  unfold clamp
  omega

/-- Grid frequency in hundredths of a hertz. The safe band for a
    50 Hz system is modelled as 4950..5050. -/
def inBand (freq : Nat) : Bool :=
  decide (4950 ≤ freq) && decide (freq ≤ 5050)

theorem inBand_bounds {freq : Nat} (h : inBand freq = true) :
    4950 ≤ freq ∧ freq ≤ 5050 := by
  unfold inBand at h
  simp at h
  exact h

/-- A clamped frequency correction always lands in the band. -/
theorem clamped_freq_in_band (freq : Nat) :
    inBand (clamp 4950 5050 freq) = true := by
  unfold inBand
  simp [lo_le_clamp, clamp_le_hi (by omega : (4950 : Nat) ≤ 5050)]

/-- Data-center cooling: fan command is clamped, so the commanded
    cooling never exceeds the configured maximum. -/
def fanCommand (maxFan requested : Nat) : Nat :=
  clamp 0 maxFan requested

theorem fan_never_exceeds_max (maxFan requested : Nat) :
    fanCommand maxFan requested ≤ maxFan :=
  clamp_le_hi (Nat.zero_le _)

/-- Traffic signals: conflicting approaches are never both green.
    The controller grants green to at most one approach per phase. -/
inductive Approach where
  | northSouth
  | eastWest
  | none
deriving DecidableEq, Repr

def greenNS (a : Approach) : Bool := a == Approach.northSouth
def greenEW (a : Approach) : Bool := a == Approach.eastWest

theorem no_conflicting_greens (a : Approach) :
    !(greenNS a && greenEW a) = true := by
  cases a <;> simp [greenNS, greenEW]

/-- Determinism: the same input state always yields the same
    clamped command. The kernel has no hidden randomness. -/
theorem command_deterministic (lo hi x : Nat) :
    clamp lo hi x = clamp lo hi x := rfl

end PowerControlAI
