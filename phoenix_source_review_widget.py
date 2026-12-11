"""User-reviewed source/license decisions. Never approves on display."""
def show_source_review(run):
    import csv
    import hashlib
    import html
    from pathlib import Path
    from datetime import datetime,timezone
    try:
        import ipywidgets as w
        from IPython.display import display,HTML,clear_output
    except ImportError:
        print('Revisa el CSV group_rights_review.csv; ipywidgets no está disponible.')
        return
    root=Path(run)/'source_derivative_v3'
    matrix=root/'group_rights_review.csv'
    with matrix.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    keys=sorted({(r['source'],r['declared_record_license']) for r in rows})
    options=[]
    for key in keys:
        selected=[r for r in rows if (r['source'],r['declared_record_license'])==key]
        label=f'{key[0]} | {key[1]} | {sum(int(r["documents"]) for r in selected):,} docs'
        options.append((label,key))
    selector=w.Dropdown(options=options,description='Fuente:',layout=w.Layout(width='95%'))
    detail=w.HTML()
    reviewer=w.Text(description='Tu nombre:',placeholder='Persona que revisa la evidencia')
    license_box=w.Text(description='Licencia:',placeholder='Condiciones exactas verificadas',layout=w.Layout(width='95%'))
    evidence=w.Text(description='Evidencia:',placeholder='URL del documento revisado',layout=w.Layout(width='95%'))
    acknowledged=w.Checkbox(value=False,description='Revisé la fuente, atribución y condiciones de estos grupos',indent=False)
    button=w.Button(description='Registrar mi revisión',button_style='warning')
    status=w.Output()
    def refresh(_=None):
        subset=[r for r in rows if (r['source'],r['declared_record_license'])==selector.value]
        acknowledged.value=False
        license_box.value=''
        evidence.value=subset[0].get('publisher_card_url','')
        detail.value=('<p>Grupos de idioma: '+str(len(subset))+' | ficha descargada: '+
            html.escape(subset[0].get('document_status',''))+'</p><p><a target="_blank" href="'+
            html.escape(subset[0].get('publisher_card_url',''),quote=True)+
            '">Abrir ficha oficial</a>. La licencia del dataset puede tener obligaciones adicionales; '
            'una etiqueta unknown no se convierte automáticamente en un permiso. '
            'Deja pendiente cualquier grupo cuya evidencia sea insuficiente.</p>')
    selector.observe(refresh,names='value');refresh()
    def save(_):
        with status:
            clear_output(wait=True)
            if not acknowledged.value or not all(v.value.strip() for v in (reviewer,license_box,evidence)):
                print('Completa nombre, licencia y evidencia; confirma la revisión antes de registrar.')
                return
            if selector.value[0]=='UNRESOLVED':
                print('No se puede registrar una fuente que no ha sido identificada.')
                return
            current_hash=hashlib.sha256(matrix.read_bytes()).hexdigest()
            with matrix.open(encoding='utf-8-sig',newline='') as f:
                current=list(csv.DictReader(f))
            subset=[r for r in current if (r['source'],r['declared_record_license'])==selector.value]
            for row in subset:
                row.update(training_allowed='yes',decision='approved',reviewer=reviewer.value.strip(),
                    observed_license=license_box.value.strip(),evidence_url=evidence.value.strip(),
                    review_date_utc=datetime.now(timezone.utc).isoformat(),
                    notes='Operator recorded documentary review; not third-party certification.')
            if hashlib.sha256(matrix.read_bytes()).hexdigest()!=current_hash:
                print('La matriz cambió durante la edición. Vuelve a abrir el panel.')
                return
            backup=matrix.with_name('group_rights_review.before_'+current_hash[:12]+'.csv')
            if not backup.exists(): backup.write_bytes(matrix.read_bytes())
            temporary=matrix.with_suffix('.csv.tmp')
            with temporary.open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(current)
            temporary.replace(matrix)
            print('Revisión registrada para',len(subset),'grupos de la fuente/licencia seleccionada.')
            print('Los demás grupos conservan su estado. Puedes revisar otro grupo o ejecutar PASO 5C.')
            acknowledged.value=False
    button.on_click(save)
    display(w.VBox([selector,detail,reviewer,license_box,evidence,acknowledged,button,status]))
