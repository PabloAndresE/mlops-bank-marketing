"""Pydantic request/response schema for the inference service.

Categorical domains are spelled out as `Literal` rather than validated dynamically from
contract.json, for two reasons: FastAPI renders them as enums in the OpenAPI docs, and an
invalid value returns a 422 naming the field without any custom code. The cost is that
this file can drift from the contract, so `tests/test_api.py::test_schema_matches_contract`
asserts they agree.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Job = Literal[
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
    "self-employed", "services", "student", "technician", "unemployed",
]
Marital = Literal["divorced", "married", "single"]
Education = Literal[
    "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
    "professional.course", "university.degree",
]
YesNo = Literal["no", "yes"]
Contact = Literal["cellular", "telephone"]
Month = Literal["apr", "aug", "dec", "jul", "jun", "mar", "may", "nov", "oct", "sep"]
DayOfWeek = Literal["fri", "mon", "thu", "tue", "wed"]
Poutcome = Literal["failure", "nonexistent", "success"]


class PredictRequest(BaseModel):
    """One client to score.

    Nullable categorical fields mirror the source encoding, where missing values arrive as
    the literal string 'unknown'. Send `null`, not 'unknown': the pipeline imputes and
    records that the value was missing, which is itself a feature.
    """

    model_config = ConfigDict(
        extra="forbid",  # a typo'd field name is an error, not a silently ignored key
        populate_by_name=True,  # accept either the dotted source name or the python one
        json_schema_extra={
            "examples": [
                {
                    "job": "technician", "marital": "married",
                    "education": "professional.course", "default": "no",
                    "housing": "yes", "loan": "no", "contact": "cellular",
                    "month": "may", "day_of_week": "mon", "poutcome": "nonexistent",
                    "age": 41, "campaign": 2, "previous": 0,
                    "pdays_since_contact": None, "was_contacted_before": 0,
                    "emp.var.rate": 1.1, "cons.price.idx": 93.994,
                    "cons.conf.idx": -36.4, "euribor3m": 4.857,
                    "nr.employed": 5191.0,
                }
            ]
        },
    )

    job: Job | None = Field(None, description="Occupation; null if unknown.")
    marital: Marital | None = Field(None, description="Marital status; null if unknown.")
    education: Education | None = Field(None, description="Education level; null if unknown.")
    default: YesNo | None = Field(None, description="Has credit in default; null if unknown.")
    housing: YesNo | None = Field(None, description="Has a housing loan; null if unknown.")
    loan: YesNo | None = Field(None, description="Has a personal loan; null if unknown.")
    contact: Contact | None = Field(None, description="Contact channel.")
    month: Month | None = Field(None, description="Month of last contact.")
    day_of_week: DayOfWeek | None = Field(None, description="Weekday of last contact.")
    poutcome: Poutcome | None = Field(None, description="Outcome of the previous campaign.")

    # Bounds come from the observed domain, widened where a tighter bound would reject a
    # plausible real client. age tops out at 98 in the data; 120 is the generous ceiling.
    age: int = Field(..., ge=17, le=120, description="Age in years.")
    campaign: int = Field(..., ge=1, le=100, description="Contacts during this campaign.")
    previous: int = Field(..., ge=0, le=50, description="Contacts before this campaign.")
    pdays_since_contact: float | None = Field(
        None, ge=0, le=999,
        description="Days since previous contact; null if never contacted.",
    )
    was_contacted_before: int = Field(
        ..., ge=0, le=1, description="1 if contacted in a previous campaign, else 0."
    )

    # Macroeconomic context of the contact month. The selected model is trained under the
    # "full" regime, so these are required. Their source names contain dots and cannot be
    # Python identifiers, hence the aliases; `populate_by_name` accepts either spelling.
    # Bounds are the observed range widened slightly -- these are published series, so a
    # value far outside it means the caller is sending something other than this indicator.
    emp_var_rate: float = Field(
        ..., alias="emp.var.rate", ge=-5.0, le=5.0,
        description="Employment variation rate, quarterly.",
    )
    cons_price_idx: float = Field(
        ..., alias="cons.price.idx", ge=85.0, le=100.0,
        description="Consumer price index, monthly.",
    )
    cons_conf_idx: float = Field(
        ..., alias="cons.conf.idx", ge=-60.0, le=0.0,
        description="Consumer confidence index, monthly.",
    )
    euribor3m: float = Field(
        ..., ge=0.0, le=10.0, description="Euribor 3-month rate, daily.",
    )
    nr_employed: float = Field(
        ..., alias="nr.employed", ge=4000.0, le=6000.0,
        description="Number of employees, quarterly (thousands).",
    )

    @model_validator(mode="after")
    def check_contact_history_consistency(self) -> "PredictRequest":
        """The two contact-history fields are a decoded pair and must agree.

        In the source, pdays=999 is a sentinel meaning 'never contacted'. Splitting it
        into a flag plus a nullable number makes the sentinel explicit, but it also makes
        it possible to send a contradiction. Reject it rather than let the imputer paper
        over it with a median that means nothing.
        """
        if self.was_contacted_before == 0 and self.pdays_since_contact is not None:
            raise ValueError(
                "was_contacted_before=0 means the client was never contacted before, so "
                "pdays_since_contact must be null (got "
                f"{self.pdays_since_contact})"
            )
        if self.was_contacted_before == 1 and self.pdays_since_contact is None:
            raise ValueError(
                "was_contacted_before=1 requires pdays_since_contact to be set"
            )
        return self


class PredictResponse(BaseModel):
    probability: float = Field(..., description="P(subscribes), in [0, 1].")
    decision: Literal["call", "skip"] = Field(..., description="Applied at `threshold`.")
    threshold: float = Field(..., description="Decision threshold used.")
    model_name: str
    model_version: int
    model_run_id: str
    calibration_warning: str = Field(
        "Score is rank-calibrated only; do not read it as a probability of subscription.",
        description="Present because class_weight='balanced' distorts probability levels.",
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: int | None = None
    model_run_id: str | None = None
    artifact_sha256: str | None = None
    integrity_verified: bool = Field(
        ..., description="True if the artifact hash matched the release manifest at load."
    )
    dataset_sha256: str | None = None
    git_commit: str | None = None
    detail: str | None = None
