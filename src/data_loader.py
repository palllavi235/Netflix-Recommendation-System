import pandas as pd
from tqdm import tqdm


def load_netflix_file(file_path):
    

    data = []
    movie_id = None

    with open(file_path, "r") as f:

        for line in tqdm(f, desc=f"Loading {file_path}"):

            line = line.strip()

            # Movie ID line
            if line.endswith(":"):
                movie_id = int(line[:-1])

            else:
                user_id, rating, date = line.split(",")

                data.append(
                    [
                        int(user_id),
                        movie_id,
                        int(rating),
                        date
                    ]
                )

    df = pd.DataFrame(
        data,
        columns=[
            "user_id",
            "movie_id",
            "rating",
            "date"
        ]
    )

    df["date"] = pd.to_datetime(df["date"])

    return df


def load_multiple_files(file_paths):
    

    dfs = []

    for file in file_paths:
        dfs.append(load_netflix_file(file))

    combined_df = pd.concat(
        dfs,
        ignore_index=True
    )

    return combined_df