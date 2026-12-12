# SNAP Higgs Dataset

## Source

SNAP Twitter Higgs Dataset

Official URL:
https://snap.stanford.edu/data/higgs-twitter.html

## Primary File

higgs-activity_time.txt.gz

## Schema

| Column | Description |
|---|---|
| source | Source user ID |
| target | Destination user ID |
| timestamp | Interaction timestamp |
| interaction | Interaction type |

## Interaction Types

- RT: Retweet
- RE: Reply
- MT: Mention

## Graph Properties

- Directed interactions
- Anonymous user IDs
- Multiple interaction types
- Timestamped events

## Data Processing Principles

1. Preserve original event direction.
2. Preserve repeated events during initial analysis.
3. Investigate automatically generated mentions.
4. Verify timestamp units.
5. Avoid temporal leakage.
6. Keep the static social graph separate
   from the dynamic interaction stream.

## Storage

Raw data: data/raw/

Processed research data: data/processed/

DyGLib-compatible data: DG_data/