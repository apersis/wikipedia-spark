"""4 jobs sur les pages vues de Wikipedia FR du jour passe en argument (API RDD).

Soumission :
    spark-submit --master spark://spark-master:7077 /work/jobs/pages_fr.py 20261101
"""

import sys

from pyspark import SparkContext, StorageLevel

# fr : desktop, fr.m : mobile. Les autres projets (fr.b, fr.d, ...) sont exclus.
PROJETS = ("fr", "fr.m")

RACINE = "/work/data/pageviews"


def parse(ligne):
    """'fr.m Tour_Eiffel 231 0' -> ('Tour_Eiffel', 231), ou None si la ligne est ecartee."""
    champs = ligne.split(" ")
    if len(champs) < 3:
        return None

    projet, page, vues = champs[0], champs[1], champs[2]

    if projet not in PROJETS:
        return None
    # la page '-' et les titres avec ':' (Special:, Discussion:, ...) ne sont pas des articles
    if page == "-" or ":" in page:
        return None

    try:
        return (page, int(vues))
    except ValueError:
        return None


def nb_mots(titre):
    """Tour_Eiffel = 2 mots."""
    return titre.count("_") + 1


def entier(n):
    """12345 -> '12 345'. Applique seulement aux nombres, jamais aux titres."""
    return "{:,}".format(n).replace(",", " ")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage : pages_fr.py <jour>   ex. pages_fr.py 20261101")
    jour = sys.argv[1]
    chemin = "{}/{}/*.gz".format(RACINE, jour)

    sc = SparkContext(appName="pages_fr-{}".format(jour))
    sc.setLogLevel("WARN")

    # une entree par article, vues additionnees sur desktop + mobile + les 24 heures
    pages = (
        sc.textFile(chemin)
        .map(parse)
        .filter(lambda couple: couple is not None)
        .reduceByKey(lambda a, b: a + b)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # Q1 : pages distinctes vues sur les 24 heures
    q1 = pages.count()

    # Q2 : vues totales sur ces pages
    q2 = pages.values().sum()

    # Q3 : les 10 articles les plus vus
    q3 = pages.takeOrdered(10, key=lambda couple: -couple[1])

    # Q4 : vues totales par nombre de mots du titre
    q4 = (
        pages.map(lambda couple: (nb_mots(couple[0]), couple[1]))
        .reduceByKey(lambda a, b: a + b)
        .sortByKey()
        .collect()
    )

    print("")
    print("=" * 60)
    print("Pages vues Wikipedia FR - {}".format(jour))
    print("=" * 60)
    print("Q1 - pages distinctes : {}".format(entier(q1)))
    print("Q2 - vues totales     : {}".format(entier(q2)))
    print("")
    print("Q3 - top 10 des articles les plus vus")
    for rang, (page, vues) in enumerate(q3, start=1):
        print("  {:>2}. {:<45} {:>10}".format(rang, page, entier(vues)))
    print("")
    print("Q4 - vues totales par nombre de mots du titre")
    for mots, vues in q4:
        print("  {:>3} mot(s) : {:>12}".format(mots, entier(vues)))
    print("=" * 60)
    print("")

    pages.unpersist()
    sc.stop()


if __name__ == "__main__":
    main()
