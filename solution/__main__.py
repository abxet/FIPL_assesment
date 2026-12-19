import argparse
import json
import sys
from pathlib import Path
import jsonschema
import os

from solution.retrieval import build_index
from solution.assistant import analyse_ticket

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / 'data' / 'schema' / 'prediction.schema.json'

def load_prediction_schema():
    if SCHEMA_PATH.exists():
        return json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    return None

def fallback_prediction(ticket):
    return {
        'ticket_id': ticket.get('ticket_id', 'T-UNKNOWN'),
        'solvable_by_ai': {
            'value': False,
            'confidence': 0.0,
            'reason': 'Ticket processing failed; routed to manual support.'
        },
        'clarity': {
            'is_clear': False,
            'missing_information': ['Complete ticket details'],
            'suggested_rewrite': 'Please provide complete ticket details.'
        },
        'classification': {
            'module': ticket.get('module', 'other')
        },
        'requires_technical_team': False,
        'visibility': 'manual',
        'solution': None,
        'technical_solution': None,
        'citations': [],
        'similar_ticket_ids': [],
        'confidence': 0.0,
        'telemetry': {
            'latency_ms': 0.0,
            'input_tokens': 0,
            'output_tokens': 0,
            'cost_usd': 0.0,
            'model': 'fallback'
        }
    }

def main():
    parser = argparse.ArgumentParser(description='AI Support Ticket Assistant CLI')
    subparsers = parser.add_subparsers(dest='command', required=True)

    parser_index = subparsers.add_parser('index', help='Build search index')
    parser_index.add_argument('--tickets', default='data/tickets/past_tickets.json')
    parser_index.add_argument('--modules', default='data/modules')
    parser_index.add_argument('--out', default='data/ticket_index.pkl')

    parser_predict = subparsers.add_parser('predict', help='Analyze tickets from JSONL')
    parser_predict.add_argument('--input', required=True)
    parser_predict.add_argument('--output', required=True)

    parser_evaluate = subparsers.add_parser('evaluate', help='Evaluate against gold practice dataset')
    parser_evaluate.add_argument('--gold', default='data/tickets/practice_tickets.json')
    parser_evaluate.add_argument('--out', default='submission/metrics.json')

    parser_view = subparsers.add_parser('view', help='View ticket prediction with role-based access control')
    parser_view.add_argument('--predictions', required=True)
    parser_view.add_argument('--ticket-id', required=True)
    parser_view.add_argument('--role', required=True, choices=['client', 'support', 'functional', 'developer'])
    parser_view.add_argument('--user', default=None)
    parser_view.add_argument('--assigned-to', default=None)

    args = parser.parse_args()

    if args.command == 'index':
        build_index(tickets_path=args.tickets, modules_dir=args.modules, index_path=args.out)

    elif args.command == 'predict':
        schema = load_prediction_schema()
        input_path = Path(args.input)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        success_count = 0
        with open(input_path, 'r', encoding='utf-8') as fin, open(output_path, 'w', encoding='utf-8') as fout:
            for line_num, line in enumerate(fin, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    ticket = json.loads(line)
                except Exception as e:
                    print(f'Warning: Malformed JSON at line {line_num}: {e}', file=sys.stderr)
                    ticket = {'ticket_id': f'T-MALFORMED-{line_num}'}
                    pred = fallback_prediction(ticket)
                    fout.write(json.dumps(pred) + '\n')
                    continue

                try:
                    pred = analyse_ticket(ticket)
                    if pred.get('solution') and isinstance(pred['solution'].get('steps'), list):
                        pred['solution']['steps'] = [s for s in pred['solution']['steps'] if s and s.strip()]
                    if schema:
                        jsonschema.validate(instance=pred, schema=schema)
                    success_count += 1
                except Exception as e:
                    tid = ticket.get('ticket_id', line_num)
                    print(f'Warning: Error processing ticket {tid}: {e}', file=sys.stderr)
                    pred = fallback_prediction(ticket)

                fout.write(json.dumps(pred) + '\n')
                count += 1

        print(f'Processed {count} tickets ({success_count} successful) -> {output_path}')

    elif args.command == 'evaluate':
        gold_path = Path(args.gold)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(gold_path, 'r', encoding='utf-8') as f:
            gold_items = json.load(f)

        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8', suffix='.jsonl') as tmp:
            tmp_name = tmp.name
            for item in gold_items:
                ticket_input = item['input']
                try:
                    pred = analyse_ticket(ticket_input)
                    if pred.get('solution') and isinstance(pred['solution'].get('steps'), list):
                        pred['solution']['steps'] = [s for s in pred['solution']['steps'] if s and s.strip()]
                except Exception:
                    pred = fallback_prediction(ticket_input)
                tmp.write(json.dumps(pred) + '\n')

        preds = []
        with open(tmp_name, 'r', encoding='utf-8') as tmp:
            for line in tmp:
                if line.strip():
                    preds.append(json.loads(line))
        try:
            Path(tmp_name).unlink()
        except Exception:
            pass

        n_tickets = len(gold_items)
        if n_tickets == 0:
            print('Error: Gold dataset is empty.', file=sys.stderr)
            sys.exit(1)

        solvable_matches = 0
        for item, pred in zip(gold_items, preds):
            gold_solvable = bool(item['gold']['solvable_by_ai'])
            pred_solvable = bool(pred['solvable_by_ai']['value'])
            if gold_solvable == pred_solvable:
                solvable_matches += 1
        solvability_accuracy = round(solvable_matches / n_tickets, 4)

        tp_clarity = fp_clarity = fn_clarity = tn_clarity = 0
        for item, pred in zip(gold_items, preds):
            gold_unclear = not bool(item['gold']['is_clear'])
            pred_unclear = not bool(pred['clarity']['is_clear'])
            if gold_unclear and pred_unclear:
                tp_clarity += 1
            elif not gold_unclear and pred_unclear:
                fp_clarity += 1
            elif gold_unclear and not pred_unclear:
                fn_clarity += 1
            else:
                tn_clarity += 1

        if (2 * tp_clarity + fp_clarity + fn_clarity) == 0:
            clarity_f1 = 1.0
        elif (tp_clarity + fp_clarity) == 0 or (tp_clarity + fn_clarity) == 0:
            clarity_f1 = 0.0
        else:
            prec = tp_clarity / (tp_clarity + fp_clarity)
            rec = tp_clarity / (tp_clarity + fn_clarity)
            if (prec + rec) == 0:
                clarity_f1 = 0.0
            else:
                clarity_f1 = round(2 * prec * rec / (prec + rec), 4)

        tp_tech = fp_tech = fn_tech = tn_tech = 0
        for item, pred in zip(gold_items, preds):
            gold_tech = bool(item['gold']['requires_technical_team'])
            pred_tech = bool(pred['requires_technical_team'])
            if gold_tech and pred_tech:
                tp_tech += 1
            elif not gold_tech and pred_tech:
                fp_tech += 1
            elif gold_tech and not pred_tech:
                fn_tech += 1
            else:
                tn_tech += 1

        if (2 * tp_tech + fp_tech + fn_tech) == 0:
            technical_routing_f1 = 1.0
        elif (tp_tech + fp_tech) == 0 or (tp_tech + fn_tech) == 0:
            technical_routing_f1 = 0.0
        else:
            prec = tp_tech / (tp_tech + fp_tech)
            rec = tp_tech / (tp_tech + fn_tech)
            if (prec + rec) == 0:
                technical_routing_f1 = 0.0
            else:
                technical_routing_f1 = round(2 * prec * rec / (prec + rec), 4)

        citation_hits = 0
        citation_total = 0
        for item, pred in zip(gold_items, preds):
            gold_sources = item['gold'].get('relevant_source_ids', [])
            if gold_sources:
                citation_total += 1
                pred_cites = {c['id'] for c in pred.get('citations', [])}
                if any(gs in pred_cites for gs in gold_sources):
                    citation_hits += 1

        if citation_total > 0:
            citation_hit_rate = round(citation_hits / citation_total, 4)
        else:
            citation_hit_rate = 0.0

        total_cost = sum(p.get('telemetry', {}).get('cost_usd', 0.0) for p in preds)
        avg_cost_usd_per_ticket = round(total_cost / n_tickets, 4)

        metrics_json = {
            'schema_version': '1.0',
            'candidate_name': os.getenv('CANDIDATE_NAME', 'AI Support Engineer'),
            'dataset': gold_path.name,
            'n_tickets': n_tickets,
            'metrics': {
                'solvability_accuracy': solvability_accuracy,
                'clarity_f1': clarity_f1,
                'technical_routing_f1': technical_routing_f1,
                'citation_hit_rate': citation_hit_rate,
                'avg_cost_usd_per_ticket': avg_cost_usd_per_ticket
            }
        }

        out_path.write_text(json.dumps(metrics_json, indent=2), encoding='utf-8')
        print(f'Evaluated {n_tickets} tickets. Metrics written to {out_path}')
        print(json.dumps(metrics_json['metrics'], indent=2))

    elif args.command == 'view':
        pred_path = Path(args.predictions)
        if not pred_path.exists():
            print(f'Error: Predictions file {pred_path} not found.', file=sys.stderr)
            sys.exit(1)

        target_ticket = None
        with open(pred_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    if p.get('ticket_id') == args.ticket_id:
                        target_ticket = p
                        break

        if not target_ticket:
            print(f'Error: Ticket ID {args.ticket_id} not found in predictions.', file=sys.stderr)
            sys.exit(1)

        role = args.role
        user = args.user
        assigned_to = args.assigned_to

        view_obj = json.loads(json.dumps(target_ticket))

        is_assigned_dev = (
            role == 'developer' and
            user is not None and
            assigned_to is not None and
            user == assigned_to
        )

        if not is_assigned_dev:
            view_obj['technical_solution'] = None
            if view_obj.get('visibility') == 'technical_restricted':
                if view_obj.get('solution'):
                    view_obj['solution']['summary'] = (
                        view_obj['solution'].get('summary', '') +
                        ' [Note: Technical fix restricted to assigned developer.]'
                    )

        print(json.dumps(view_obj, indent=2))

if __name__ == '__main__':
    main()
