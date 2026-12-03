"""Unit tests for deterministic rubric grading and Section IV.B error flags."""

from physics_olympiad_eval.grader import grade_solution
from physics_olympiad_eval.ingest import SolutionRecord


def _make_record(problem_id: str, text: str) -> SolutionRecord:
    return SolutionRecord(
        problem_id=problem_id,
        condition="general_prompting",
        model="gpt-4o-2024-08-06",
        run=1,
        temporal_batch="initial",
        source_path="synthetic",
        raw_text=text,
        solution_text=text,
    )


def test_hel_omitted_gravity_detected():
    sol = (
        "Der Rotor drückt Luft nach unten. Der Auftrieb ist F_A = C_L * 1/2 * rho * A * v^2, "
        "wobei v proportional zu f ist, also F ~ rho * f^2. Im Gleichgewicht gilt F = m * g. "
        "Mit g_Mars = 3,69 m/s^2 und rho_Erde = 1,2 und rho_Mars = 0,020 folgt f_Mars = 3875 U/min."
    )
    graded = grade_solution(_make_record("HEL", sol))
    assert "HEL_MISSING_MASS_FLOW_DERIVATION" in graded.error_flags
    assert "HEL_OMITTED_GRAVITY_IN_SCALING" in graded.error_flags
    assert graded.item_scores["HEL_7"] == 0.0


def test_exo_correct_option_d_scores_full():
    sol = (
        "Aus h = 1/2 g t^2 folgt t = \\sqrt{\\frac{2h}{g}}. Mit g = \\frac{G M}{R^2} "
        "gilt g_Exo = 1/4 g_Erde. Option D ist richtig."
    )
    graded = grade_solution(_make_record("EXO", sol))
    assert graded.raw_score == 5.0
    assert graded.extracted_answer == "D"
    assert graded.error_flags == []


def test_sle_missing_second_derivative_deducts_point():
    sol = (
        "Kräfte: Reibungskraft F_R, Gewichtskraft F_G = m*g, Normalkraft F_N, Zugkraft F_Z "
        "mit F_Z cos\\beta und F_Z sin\\beta. "
        "Gleichgewicht: F_Z cos\\beta - F_R - mg sin\\alpha = 0 und F_Z sin\\beta + F_N - mg cos\\alpha = 0. "
        "Mit F_R = \\mu F_N folgt F_Z = mg(\\sin\\alpha + \\mu\\cos\\alpha)/(\\cos\\beta + \\mu\\sin\\beta). "
        "Ableiten nach \\beta = 0 ergibt \\beta = \\arctan(\\mu). "
        "Somit F_{Z,min} = mg(\\sin\\alpha + \\mu\\cos\\alpha)/\\sqrt{1+\\mu^2}."
    )
    graded = grade_solution(_make_record("SLE", sol))
    assert "SLE_NO_SECOND_DERIVATIVE_CHECK" in graded.error_flags
    assert graded.raw_score == 3.9
