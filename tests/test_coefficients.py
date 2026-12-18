import pytest
from pytest import approx

from pySEQTarget import SEQopts, SEQuential
from pySEQTarget.data import load_data


def test_ITT_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -6.828506035553407,
        0.18935003090041902,
        0.033715156987629266,
        -0.00014691202235029346,
        0.044566165558944326,
        0.0005787770439053261,
        0.12717241010542563,
        0.0032906669395295026,
        -0.01339242049205771,
        0.20072409918428052,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PreE_dose_response_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="dose-response",
        parameters=SEQopts(weighted=True, weight_preexpansion=True),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -4.838361606118745,
        0.0555200193349395,
        -0.000588987903925482,
        -0.008977364567147181,
        0.00022025518488454974,
        0.01046828606393553,
        0.0007774475011663997,
        0.13972199132132426,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PostE_dose_response_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="dose-response",
        parameters=SEQopts(weighted=True, weight_preexpansion=False),
    )

    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -6.265901713761531,
        0.048626017624679704,
        -0.0004688287307505834,
        -0.003975906839775267,
        0.00016676441745740924,
        0.03866279977096397,
        0.0005928449623613982,
        0.14065954021957594,
        0.0030001459817949844,
        -0.02106338184559446,
        0.14867250693140854,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PreE_censoring_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(weighted=True, weight_preexpansion=True),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -4.866811032893474,
        0.48052384773425627,
        0.029219605971331802,
        4.518185255729768e-05,
        -0.013811946311246277,
        0.0011309893093644648,
        0.04763133686352373,
    ]

    assert matrix == approx(expected, rel=1e-3)


def test_PostE_censoring_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(weighted=True, weight_preexpansion=False),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -9.172266785106519,
        0.4707554720116625,
        0.029021087196430605,
        7.8937226861939e-05,
        0.06700192286925702,
        0.0005834323664644191,
        0.08162617232478116,
        0.004870212765388434,
        0.013503198983327514,
        0.4466573801510379,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PreE_censoring_excused_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            weighted=True,
            weight_preexpansion=True,
            excused=True,
            excused_colnames=["excusedZero", "excusedOne"],
        ),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -4.804650815594313,
        0.15964610209528257,
        0.029097252181086327,
        -4.654535663714614e-05,
        0.007817954062830172,
        0.0008537393051722129,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PostE_censoring_excused_coefs():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            weighted=True,
            weight_preexpansion=False,
            excused=True,
            excused_colnames=["excusedZero", "excusedOne"],
        ),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    # SEQTaRget, with rows after an excused switch left out of the weight models
    expected = [
        -8.41953425848177,
        0.18955280364407,
        0.0349187851096826,
        -0.000135511369293933,
        0.0682176400796841,
        0.000491012022676729,
        0.152926017897595,
        0.00161412632543568,
        0.00142430656377024,
        0.368182738409136,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PreE_LTFU_ITT():
    data = load_data("SEQdata_LTFU")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(
            weighted=True, weight_preexpansion=True, cense_colname="LTFU"
        ),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -21.640562053561073,
        0.06852515972631311,
        0.028751019561197418,
        -0.0005762181500554517,
        0.2855438174370584,
        -0.0013730471122256052,
        -0.19004771044056396,
        0.006589451846069475,
        -0.44899973509857344,
        1.3875130951733505,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PostE_LTFU_ITT():
    data = load_data("SEQdata_LTFU")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(
            weighted=True, weight_preexpansion=False, cense_colname="LTFU"
        ),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -21.638981392234413,
        0.06850547874247659,
        0.02874572640721577,
        -0.0005760278247524966,
        0.2855200268142661,
        -0.0013729693434970476,
        -0.1901847051810351,
        0.006586770631265142,
        -0.4490558452282004,
        1.3873546219096944,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_ITT_multinomial():
    data = load_data("SEQdata_multitreatment")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(treatment_level=[1, 2]),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -47.505262164163625,
        1.76628017234151,
        0.14473536056627245,
        -0.003725499516376173,
        0.2893070991930884,
        -0.004266608123938117,
        22.79205044396338,
        0.05574429164512122,
        0.7847862691929901,
        1.4703411759229423,
    ]
    assert matrix == approx(expected, rel=1e-3)


@pytest.mark.filterwarnings("ignore:overflow encountered in exp:RuntimeWarning")
def test_weighted_multinomial():
    data = load_data("SEQdata_multitreatment")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            weighted=True, weight_preexpansion=True, treatment_level=[1, 2]
        ),
    )
    s.expand()
    s.fit()
    # The outcome model has no events in arm 2, so its fit diverges (and
    # overflows); pin the multinomial weights instead
    stats = s.weight_stats.row(0, named=True)
    expected = {
        "weight_min": 0.6247271882268575,
        "weight_max": 1.3120226973615323,
        "weight_mean": 0.9947273760015201,
        "weight_std": 0.05493659250756025,
        "weight_p01": 0.8251337794242161,
        "weight_p25": 0.972097606970619,
        "weight_p50": 0.9968156083037403,
        "weight_p75": 1.0164134507964089,
        "weight_p99": 1.1626440219480307,
    }
    assert stats == approx(expected, rel=1e-3)


def test_ITT_visit():
    data = load_data("SEQdata_LTFU")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(
            weighted=True, weight_preexpansion=True, visit_colname="LTFU"
        ),
    )
    s.expand()
    s.fit()
    matrix = s.outcome_model[0]["outcome"].summary2().tables[1]["Coef."].to_list()
    expected = [
        -21.636346991788276,
        0.06813705852786496,
        0.02874152772603635,
        -0.0005734047013500563,
        0.2854740212699898,
        -0.0013729662310668182,
        -0.1939555961858531,
        0.006501915963316852,
        -0.4467079969655381,
        1.3870473474960576,
    ]
    assert matrix == approx(expected, rel=1e-3)


def test_PostE_multinomial_censoring_excused_coefs():
    s = SEQuential(
        load_data("SEQdata_multitreatment"),
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            treatment_level=[0, 1],
            weighted=True,
            weight_preexpansion=False,
            excused=True,
            excused_colnames=["excusedZero", "excusedOne"],
        ),
    )
    s.expand()
    s.fit()
    coef = s.outcome_model[0]["outcome"].params
    # SEQTaRget, with rows after an excused switch left out of the weight
    # models. sex is separated, so only its sum with the intercept is fixed.
    expected = {
        "tx_init_bas[T.1]": -3.0703146477895,
        "followup": 0.246221119561714,
        "followup_sq": -0.016357496576872,
        "trial": 0.831553677079443,
        "trial_sq": -0.0197946538073209,
        "N_bas": -0.0216071548870538,
        "L_bas": 0.20461580002412,
        "P_bas": -2.50855880515895,
    }
    assert coef[list(expected)].to_list() == approx(list(expected.values()), rel=1e-3)
    assert coef["Intercept"] + coef["sex"] == approx(
        -16.0474145432402 + 17.4121379497436, rel=1e-3
    )
