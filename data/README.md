# Data

This directory is a placeholder. The repository does not redistribute the raw NHTSA Standing General Order data or the cleaned ADS crash table.

## ADS crash severity example

The ADS reproduction workflow expects a cleaned Excel file with one row per crash incident and the following columns:

```text
Incident_Month
Is_Weekend
Incident_Hour
RoadwayType_Group
RoadSurface_Group
RoadCondition_Group
Lighting_Group
Weather_Group
CrashWith_Group
CPMovement_Group
SVMovement_Group
Mileage_Group
VehicleAge_Group
PostedSpeedLimit_Group
Injury_3Class
```

`Injury_3Class` should use these labels before modeling:

```text
No_Injury
Minor_Injury
ModeratePlus_Injury
```

The ADS workflow maps the labels to `0`, `1`, and `2`.

## Other tasks

For a different tabular classification task, users can reuse the ECAS core utilities with their own feature table, candidate pool, evidence scores, and class-wise acceptance targets.
