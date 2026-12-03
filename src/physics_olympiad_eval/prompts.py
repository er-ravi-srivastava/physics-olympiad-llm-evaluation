"""Modular prompting templates from Tschisgale et al. (2025), Fig. 1 & Fig. 2.

All LLM solutions in the study were generated using German prompts. Both the
original German wording (verified from the dataset prompts) and the authors'
English translations (Fig. 2) are provided here.
"""

from __future__ import annotations

from typing import Literal

PromptTechnique = Literal[
    "no_prompting",
    "general_prompting",
    "CoT_prompting",
    "few_shot_prompting",
]
Language = Literal["de", "en"]

GENERAL_PROMPT_DE = (
    "Du bist ein Experte im Lösen physikalischer Probleme.\n"
    "Löse folgendes physikalisches Problem. Kommentiere deinen Lösungsweg so ausführlich, "
    "dass die einzelnen Lösungsschritte nachvollzogen werden können. Gib verwendete Näherungen "
    "und Annahmen explizit an, auch wenn im Aufgabentext dazu nicht aufgefordert wird."
)

GENERAL_PROMPT_EN = (
    "Solve the following physics problem. Provide a detailed explanation of your solution "
    "so that each step can be followed. Explicitly state any approximations and assumptions "
    "you make, even if they are not explicitly requested in the problem statement."
)

COT_PROMPT_DE = (
    "Beginne damit, die für das Problem relevanten Annahmen und Idealisierungen zu benennen. "
    "Identifiziere anschließend potenziell relevante physikalische Konzepte. "
    "Nutze diese Konzepte, um das Problem zu lösen, und bewerte abschließend die Plausibilität deiner Lösung."
)

COT_PROMPT_EN = (
    "Start by stating the assumptions and idealizations relevant to the problem. "
    "Next, identify potentially relevant physics concepts. "
    "Use these concepts to solve the problem, and finally, assess the plausibility of your solution."
)

SINGLE_SHOT_PROMPT_DE = (
    "Hier ist ein Beispielproblem mit einer Lösung, die diesen Ansatz veranschaulicht:\n\n"
    "Eine kleine Masse bewegt sich entlang einer Bahn, die einen vertikalen Looping enthält. "
    "Die Masse startet aus einer Höhe über dem höchsten Punkt des Loopings. Bestimme die minimale "
    "Starthöhe, die erforderlich ist, damit die Masse den Looping durchläuft, ohne herunterzufallen.\n\n"
    "Zunächst müssen Annahmen und Idealisierungen getroffen werden. Die kleine Masse wird als "
    "Punktmasse behandelt, was bedeutet, dass die Bewegung reibungsfrei ist und keine Rotation "
    "berücksichtigt werden muss. Außerdem wird der Looping als kreisförmige Bahn angenommen.\n\n"
    "Als Nächstes müssen relevante physikalische Konzepte identifiziert werden. Erstens gilt der "
    "Energieerhaltungssatz, das heißt, die Gesamtenergie der Masse, bestehend aus potentieller und "
    "kinetischer Energie, bleibt konstant. Zusätzlich muss im Looping eine Zentripetalkraft wirken, "
    "da sich die Masse auf einer Kreisbahn bewegt. Insbesondere muss am höchsten Punkt des Loopings "
    "die Zentripetalkraft genau gleich der auf die Masse wirkenden Gewichtskraft sein.\n\n"
    "Anschließend soll das Problem mithilfe der identifizierten physikalischen Konzepte gelöst werden. "
    "Zu Beginn befindet sich die Masse in Ruhe in der Höhe h und besitzt daher nur potentielle Energie "
    "E_pot,1 = mgh. Am höchsten Punkt des Loopings besitzt die Masse sowohl potentielle als auch "
    "kinetische Energie, gegeben durch E_pot,2 + E_kin = mg*2R + 1/2 mv^2, wobei 2R der Durchmesser des "
    "Loopings und v die Geschwindigkeit der Masse am höchsten Punkt des Loopings ist. Durch Anwenden "
    "des Energieerhaltungssatzes erhalten wir E_pot,1 = E_pot,2 + E_kin, also mgh = mg*2R + 1/2 mv^2. "
    "Dividieren beider Seiten durch mg ergibt h = 2R + v^2/(2g). Die Geschwindigkeit v bzw. v^2 lässt "
    "sich nun bestimmen, indem man nutzt, dass am höchsten Punkt des Loopings die Gewichtskraft F_G = mg "
    "gleich der Zentripetalkraft F_Z = mv^2/R ist, was zu mg = mv^2/R führt. Umstellen nach v^2 ergibt "
    "v^2 = gR. Einsetzen in die Gleichung für h liefert h = 2R + v^2/(2g) = 2R + gR/(2g) = 2R + R/2 = 5R/2. "
    "Somit beträgt die minimale Starthöhe 2,5R.\n\n"
    "Schließlich sollte das Ergebnis auf Plausibilität geprüft werden, beispielsweise durch eine "
    "Einheitenanalyse oder logische Überlegungen. Die Lösung 2,5R hat die Dimension einer Länge, "
    "genau wie die gesuchte Höhe. Zudem ist die erforderliche Höhe 2,5R größer als die Loopinghöhe 2R, "
    "was aufgrund der Energieerhaltung ebenfalls sinnvoll ist. Daher erscheint das Ergebnis plausibel.\n\n"
    "Löse nun das folgende Problem:"
)

SINGLE_SHOT_PROMPT_EN = (
    "Here is a sample problem with a solution illustrating this approach:\n\n"
    "A small mass moves along a path that includes a vertical loop. The mass starts from a height "
    "above the highest point of the loop. Determine the minimum starting height required for the mass "
    "to complete the loop without falling down.\n\n"
    "First, assumptions and idealizations must be made. The small mass is treated as a point mass, "
    "which means that the motion is frictionless and rotation does not need to be considered. "
    "Furthermore, the loop is assumed to be a circular path.\n\n"
    "Next, relevant physics concepts must be identified. First, the law of energy conservation holds, "
    "meaning that the total energy of the mass, consisting of potential and kinetic energy, remains "
    "constant. Additionally, a centripetal force must act in the loop since the mass follows a circular "
    "trajectory. In particular, at the highest point of the loop, the centripetal force must be exactly "
    "equal to the gravitational force acting on the mass.\n\n"
    "The problem should then be solved using the identified physics concepts. Initially, the mass is at "
    "rest at height h and therefore has only potential energy E_pot,1 = mgh. At the highest point of the "
    "loop, the mass has both potential and kinetic energy, given by E_pot,2 + E_kin = mg*2R + 1/2mv^2, "
    "where 2R is the diameter of the loop and v is the velocity of the mass at the highest point of the "
    "loop. Applying the law of energy conservation, we obtain E_pot,1 = E_pot,2 + E_kin, so "
    "mgh = mg*2R + 1/2mv^2. Dividing both sides by mg yields h = 2R + v^2/(2g). The velocity v, or rather "
    "v^2, can now be determined using the fact that at the highest point of the loop, the gravitational "
    "force F_G = mg is equal to the centripetal force F_Z = mv^2/R, leading to mg = mv^2/R. Rearranging "
    "for v^2 gives v^2 = gR. Substituting this into the equation for h yields h = 2R + v^2/(2g) = 2R + "
    "gR/(2g) = 2R + R/2 = 5R/2. Thus, the minimum starting height is 2.5R.\n\n"
    "Finally, the result should be checked for plausibility, for example, through a unit analysis or "
    "logical reasoning. The solution 2.5R has the dimension of a length, just like the required height. "
    "Moreover, the required height 2.5R is greater than the loop height 2R, which is also reasonable "
    "based on energy conservation. Therefore, the result appears to be plausible.\n\n"
    "Now, solve the following problem:"
)


def build_prompt(
    problem_text: str,
    technique: PromptTechnique,
    language: Language = "de",
) -> str:
    """Construct the modular prompt following Fig. 1 of Tschisgale et al. (2025)."""
    if technique == "no_prompting":
        return problem_text.strip()

    general = GENERAL_PROMPT_DE if language == "de" else GENERAL_PROMPT_EN
    cot = COT_PROMPT_DE if language == "de" else COT_PROMPT_EN
    shot = SINGLE_SHOT_PROMPT_DE if language == "de" else SINGLE_SHOT_PROMPT_EN

    if technique == "general_prompting":
        parts = [general, problem_text.strip()]
    elif technique == "CoT_prompting":
        parts = [general, cot, problem_text.strip()]
    elif technique == "few_shot_prompting":
        parts = [general, cot, shot, problem_text.strip()]
    else:
        raise ValueError(f"Unsupported prompting technique: {technique}")

    return "\n\n".join(parts)
