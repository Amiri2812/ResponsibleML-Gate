"""ResponsibleML Gate - dashboard en lecture seule des résultats du pipeline."""
import json
from pathlib import Path
from math import isfinite

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'artifacts' / 'results.json'
LABELS = {'performance': 'Performance', 'drift': 'Data Drift',
          'fairness': 'Équité', 'documentation': 'Documentation'}
ALIASES = {'data_drift': 'drift', 'model_card': 'documentation',
           'model_card_check': 'documentation', 'fairness_check': 'fairness'}


def normalize_key(value):
    return str(value).lower().strip().replace('-', '_').replace(' ', '_')


def as_dict(value):
    return value if isinstance(value, dict) else {}


def candidate_rows(payload):
    """Accepte une liste, une collection nommée ou un dictionnaire par candidat."""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ('results', 'candidates', 'models', 'model_results', 'candidate_results', 'evaluations', 'runs'):
        if isinstance(payload.get(key), (dict, list)):
            rows = candidate_rows(payload[key])
            if rows:
                return rows
    if any(k in payload for k in ('candidate_id', 'model_id')):
        return [payload]
    return [dict(v, candidate_id=v.get('candidate_id', k))
            for k, v in payload.items() if isinstance(v, dict)
            and (normalize_key(k).startswith('model_') or normalize_key(k) in ('a', 'b', 'c'))]


def candidate_name(row):
    return str(row.get('candidate_id') or row.get('model_id') or row.get('model_name')
               or row.get('id') or row.get('name') or 'Candidat non identifié')


def containers(row):
    yield row
    for key in ('gate', 'governance', 'gate_result', 'governance_result', 'gate_decision', 'governance_decision', 'decision', 'evaluation', 'evaluation_results', 'result'):
        if isinstance(row.get(key), dict):
            yield row[key]


def control_results(row):
    found = {}
    def add(key, value):
        key = normalize_key(key)
        key = ALIASES.get(key, key)
        if key in LABELS and isinstance(value, dict):
            found.setdefault(key, {}).update(value)
    for obj in containers(row):
        for key, value in obj.items():
            add(key, value)
        for key in ('controls', 'checks', 'control_results', 'check_results', 'metrics', 'thresholds'):
            group = obj.get(key)
            if isinstance(group, list):
                for item in group:
                    if isinstance(item, dict):
                        add(item.get('name') or item.get('control') or item.get('check') or item.get('type'), item)
            elif isinstance(group, dict):
                for name, value in group.items():
                    if key == 'thresholds' and isinstance(value, dict):
                        add(name, {'thresholds': value})
                    elif key == 'metrics' and isinstance(value, dict):
                        add(name, {'metrics': value})
                    else:
                        add(name, value)
    return found


def decision(row):
    for obj in containers(row):
        for key in ('decision', 'status', 'final_decision', 'gate_decision', 'governance_decision', 'gate_status'):
            value = obj.get(key)
            if isinstance(value, str):
                value = value.upper().strip()
                if value in ('APPROVED', 'BLOCKED'):
                    return value
    for obj in containers(row):
        if isinstance(obj.get('approved'), bool):
            return 'APPROVED' if obj['approved'] else 'BLOCKED'
    return 'NON RENSEIGNÉ'


def passed(control):
    value = control.get('passed')
    if isinstance(value, bool):
        return value
    status = str(control.get('status', '')).upper()
    if status in ('PASS', 'PASSED', 'SUCCESS'):
        return True
    if status in ('FAIL', 'FAILED', 'BLOCKED'):
        return False
    return None


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if isfinite(value) else None


def metric(row, control, key):
    c = control_results(row).get(control, {})
    keys = (key, 'f1') if key == 'f1_score' else (key,)
    for group in (as_dict(c.get('metrics')), c, as_dict(row.get('metrics')), row):
        for k in keys:
            val = number(group.get(k))
            if val is not None:
                return val
    return None


def threshold(row, control, key):
    return number(as_dict(control_results(row).get(control, {}).get('thresholds')).get(key))


def fmt(value, percent=False):
    return '—' if value is None else (f'{value:.2%}' if percent else f'{value:.4f}')


def control_label(value):
    return {True: '✓ Validé', False: '✗ Échec', None: '— Non renseigné'}[value]


def comparison(rows, specs):
    records = []
    for row in rows:
        record = {'Candidat': candidate_name(row)}
        for label, control, key in specs:
            record[label] = metric(row, control, key)
        records.append(record)
    return pd.DataFrame(records).set_index('Candidat')


def chart_table(frame):
    st.dataframe(frame, use_container_width=True)
    available = frame.select_dtypes(include='number').dropna(axis=1, how='all')
    if not available.empty:
        st.bar_chart(available)
    else:
        st.info('Aucune métrique numérique disponible dans le fichier.')


def show_threshold(rows, control, key, description, percent=False):
    vals = {candidate_name(r): threshold(r, control, key) for r in rows}
    known = {k: v for k, v in vals.items() if v is not None}
    if known:
        st.caption(description + ' : ' + ' | '.join(f'{k}: {fmt(v, percent)}' for k, v in known.items()))
    else:
        st.caption(description + ' : seuil non renseigné dans les contrôles exportés.')


def group_frame(data):
    if not isinstance(data, dict) or not data:
        return pd.DataFrame()
    return pd.DataFrame.from_dict({str(k): v for k, v in data.items() if isinstance(v, dict)}, orient='index')


def main():
    st.set_page_config(page_title='ResponsibleML Gate', page_icon='🛡️', layout='wide')
    st.title('ResponsibleML Gate')
    st.caption('MLOps & IA responsable • ENSA Fès • Douae Chaibi & Abdelhadi Amiri')
    st.sidebar.header('Gouvernance ML')
    st.sidebar.caption('Source : artifacts/results.json')
    st.sidebar.button('Actualiser les résultats')
    if not RESULTS.is_file():
        st.error('Fichier artifacts/results.json introuvable. Exécutez le pipeline avant de lancer le dashboard.')
        st.code('python pipeline.py', language='powershell')
        st.stop()
    try:
        raw = RESULTS.read_text(encoding='utf-8-sig')
        payload = json.loads(raw)
    except (OSError, ValueError) as exc:
        st.error(f'Impossible de lire les résultats : {exc}')
        st.stop()
    rows = candidate_rows(payload)
    if not rows:
        st.warning('Structure JSON non reconnue. Aucun résultat ne sera supposé.')
        st.json(payload)
        st.stop()
    names = [candidate_name(r) for r in rows]
    selected = st.sidebar.multiselect('Candidats à afficher', list(dict.fromkeys(names)), default=list(dict.fromkeys(names)))
    rows = [r for r in rows if candidate_name(r) in selected]
    if not rows:
        st.info('Sélectionnez au moins un candidat.')
        st.stop()
    tabs = st.tabs(['Vue globale', 'Performance', 'Data Drift', 'Équité', 'Gouvernance'])
    with tabs[0]:
        st.subheader('Synthèse des décisions')
        decisions = [decision(r) for r in rows]
        a, b, c, d = st.columns(4)
        a.metric('Candidats', len(rows))
        b.metric('Approuvés', decisions.count('APPROVED'))
        c.metric('Bloqués', decisions.count('BLOCKED'))
        d.metric('Non renseignés', decisions.count('NON RENSEIGNÉ'))
        table = []
        for r in rows:
            controls = control_results(r)
            table.append({'Candidat': candidate_name(r), **{label: control_label(passed(controls.get(k, {}))) for k, label in LABELS.items()}, 'Décision': decision(r)})
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
        for r in rows:
            failed = [LABELS[k] for k, v in control_results(r).items() if passed(v) is False]
            text = f'{candidate_name(r)} — {decision(r)}' + (': ' + ', '.join(failed) if failed else '')
            if decision(r) == 'APPROVED':
                st.success(text)
            elif decision(r) == 'BLOCKED':
                st.error(text)
            else:
                st.info(text)
        st.caption('Les décisions sont celles exportées par le pipeline, pas recalculées par le dashboard.')
    with tabs[1]:
        st.subheader('Performances des modèles')
        chart_table(comparison(rows, [(label, 'performance', key) for label, key in [('Accuracy', 'accuracy'), ('Precision', 'precision'), ('Recall', 'recall'), ('F1-score', 'f1_score')]]))
        show_threshold(rows, 'performance', 'min_accuracy', 'Accuracy minimale', True)
        for r in rows:
            control = control_results(r).get('performance', {})
            matrix = as_dict(control.get('metrics')).get('confusion_matrix', control.get('confusion_matrix'))
            if isinstance(matrix, list) and len(matrix) == 2 and all(isinstance(x, list) and len(x) == 2 for x in matrix):
                with st.expander(f'Matrice de confusion — {candidate_name(r)}'):
                    st.dataframe(pd.DataFrame(matrix, index=['Réel 0', 'Réel 1'], columns=['Prédit 0', 'Prédit 1']))
    with tabs[2]:
        st.subheader('Stabilité des distributions')
        chart_table(comparison(rows, [('PSI maximal', 'drift', 'max_psi'), ('PSI moyen', 'drift', 'mean_psi')]))
        show_threshold(rows, 'drift', 'max_psi', 'PSI maximal autorisé')
        for r in rows:
            control = control_results(r).get('drift', {})
            metrics = as_dict(control.get('metrics'))
            psi = metrics.get('psi_by_feature', control.get('psi_by_feature'))
            with st.expander(candidate_name(r), expanded=True):
                if isinstance(psi, dict) and psi:
                    s = pd.Series({k: number(v) for k, v in psi.items()}, dtype='float64').dropna().sort_values(ascending=False)
                    if not s.empty:
                        chart_table(s.to_frame('PSI'))
                else:
                    st.info('PSI par variable non disponible.')
                drifted = metrics.get('drifted_features', control.get('drifted_features'))
                if isinstance(drifted, list):
                    st.write('Variables signalées : ' + (', '.join(map(str, drifted)) or 'aucune'))
        st.caption('Un drift détecté ne prouve pas à lui seul une baisse de performance.')
    with tabs[3]:
        st.subheader('Audit des écarts entre groupes')
        chart_table(comparison(rows, [('Égalité des chances', 'fairness', 'equal_opportunity_difference'), ('Parité démographique', 'fairness', 'demographic_parity_difference')]))
        show_threshold(rows, 'fairness', 'max_equal_opportunity_gap', 'Écart maximal d’égalité des chances')
        for r in rows:
            control = control_results(r).get('fairness', {})
            metrics = as_dict(control.get('metrics'))
            groups = group_frame(metrics.get('group_metrics', control.get('group_metrics')))
            with st.expander(candidate_name(r), expanded=True):
                if groups.empty:
                    st.info('Métriques par groupe non disponibles.')
                else:
                    st.dataframe(groups, use_container_width=True)
                    columns = [k for k in ('selection_rate', 'true_positive_rate', 'false_positive_rate', 'tpr', 'fpr', 'accuracy') if k in groups]
                    if columns:
                        chart_table(groups[columns].apply(pd.to_numeric, errors='coerce'))
        st.caption('Le respect d’un seuil d’équité ne garantit pas l’absence de discrimination.')
    with tabs[4]:
        st.subheader('Traçabilité des contrôles')
        for r in rows:
            name = candidate_name(r)
            st.markdown(f'#### {name} — {decision(r)}')
            controls = control_results(r)
            for k, label in LABELS.items():
                control = controls.get(k, {})
                with st.expander(f'{label} · {control_label(passed(control))}'):
                    if not control:
                        st.info('Contrôle non renseigné dans le JSON.')
                    else:
                        st.write(control.get('message', 'Aucun message exporté.'))
                        st.json(control)
            for obj in containers(r):
                for key in ('promoted', 'promotion_status', 'mlflow_run_id', 'run_id', 'model_version', 'reasons', 'failed_controls', 'blocking_reasons'):
                    if key in obj:
                        st.write(key, obj[key])
            safe = normalize_key(name)
            if safe in ('model_a', 'model_b', 'model_c'):
                path = ROOT / 'model_cards' / f'{safe}.yaml'
                with st.expander('Model Card'):
                    if path.is_file():
                        st.code(path.read_text(encoding='utf-8'), language='yaml')
                    else:
                        st.info('Model Card locale introuvable.')
        st.download_button('Télécharger les résultats JSON originaux', raw, file_name='results.json', mime='application/json')
        with st.expander('JSON original — vérification du schéma'):
            st.json(payload)
    st.divider()
    st.caption('Démonstration académique • aucune décision de production réelle effectuée par cette interface.')


if __name__ == '__main__':
    main()
