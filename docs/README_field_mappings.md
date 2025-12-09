# Configuration YAML Optionnelle

Ce fichier `field_mappings.yaml` est **OPTIONNEL**.

## Mode Automatique (Recommandé)

Le pipeline fonctionne **sans ce fichier** et extraira automatiquement tous les champs détectés :

- ✅ Génération automatique des noms de champs à partir des étiquettes
- ✅ Détection de tous les types de champs (texte, cases à cocher, signatures)
- ✅ Pas besoin de définir le schéma à l'avance
- ✅ S'adapte à n'importe quel formulaire

**Vous pouvez supprimer ce fichier si vous voulez une extraction totalement automatique.**

---

## Mode Avec Schéma (Optionnel)

Si vous voulez **valider** ou **normaliser** certains champs spécifiques, vous pouvez définir un schéma partiel :

```yaml
form_schema:
  # Définissez seulement les champs que vous voulez valider
  date_naissance:
    type: "date"
    format: "YYYY-MM-DD"
    validation_regex: "\\d{4}-\\d{2}-\\d{2}"
  
  email:
    type: "email"
    validation_regex: "[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"
```

**Les champs non définis ici seront quand même extraits automatiquement !**

---

## Comportement du Pipeline

1. **Avec ce fichier vide ou absent** → Extraction 100% automatique
2. **Avec schéma partiel** → Validation des champs définis + extraction automatique des autres
3. **Avec schéma complet** → Validation stricte (mais toujours extraction des champs non définis)

**Recommandation** : Laissez ce fichier vide ou supprimez-le pour une flexibilité maximale.
