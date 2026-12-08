#Tipo de código: python

# NUEVO ARCHIVO: slr_agent/ui/panels/quarantine_resolution.py
# Crear este archivo nuevo con el siguiente contenido completo

import gradio as gr

def build_quarantine_resolution_panel(data: dict, ui_handler) -> gr.Blocks:
    """Build a Gradio panel for resolving quarantined TEC fields.

    This panel is shown during Stage 5 (Extraction) when papers have quarantined fields. It allows the operator to:
    - Accept the LLM-extracted value (promote to extracted_data)
    - Edit the value and promote the edited version
    - Discard the value (keep in quarantine)

    Args:
        data: Checkpoint data containing 'papers' list with quarantined_fields
        ui_handler: UIHandler instance for resuming the pipeline
       
    Returns:
        gr.Blocks: The quarantine resolution panel

    """

    papers = data.get("papers", [])
    
    with gr.Blocks() as panel:
        gr.Markdown("## Stage 5b: Quarantined Fields Resolution")
        gr.Markdown(
            "The following fields could not be automatically verified against the paper text. "
            "For each field, decide whether to **accept** the LLM's extracted value, "
            "**edit** it and accept the edited version, or **discard** it (keep in quarantine).\n\n"
            "Fields marked as 'accept' or 'edit' will be promoted to extracted_data and "
            "included in the synthesis. Fields marked as 'discard' will remain in quarantine."
        )
        
        # Track all quarantine inputs for the approve handler
        # Each entry: (pmid, field_name, value_input_component, action_radio_component)

        quarantine_inputs = []
        
        for paper in papers:
            pmid = paper.get("pmid", "")
            title = paper.get("title", "")[:60]
            quarantined = paper.get("quarantined_fields", [])
            
            # Skip papers with no quarantined fields
            if not quarantined:
                continue
            
            with gr.Accordion(f"{pmid} — {title}", open=False):
                gr.Markdown(f"**Paper:** {title}")
                gr.Markdown(f"**Quarantined fields:** {len(quarantined)}")

                for qf in quarantined:
                    field_name = qf.get("field_name", "")
                    value = qf.get("value", "")
                    reason = qf.get("reason", "No matching span found")

                    gr.Markdown("---")
                    gr.Markdown(f"### **{field_name}**")

                    with gr.Row():
                        with gr.Column(scale=2):
                            gr.Markdown(f"**Current value:** `{value}`")
                            gr.Markdown(f"**Quarantine reason:** {reason}")                        

                        with gr.Column(scale=1):
                            value_input = gr.Textbox(
                                label=f"Edited value for {field_name}",
                                value=value,
                                lines=2,
                                placeholder="Edit the value if needed, or leave as-is to accept"
                            )

                            action_radio = gr.Radio(
                                choices=[
                                    ("Accept (promote original value)", "accept"),
                                    ("Edit and accept (promote edited value)", "edit"),
                                    ("Discard (keep in quarantine)", "discard")
                                ],
                                value="accept",
                                label=f"Action for {field_name}",
                            )
            
                    quarantine_inputs.append((pmid, field_name, value_input, action_radio))       

        # If no quarantined fields, show message and skip button
        if not quarantine_inputs:
            gr.Markdown("✅ **No quarantined fields to resolve.** Click 'Continue to Next Stage' below.")
            continue_btn = gr.Button("Continue to Next Stage", variant="primary")

            def on_continue():
                ui_handler.resume({**data, "action": "approve"})
                return "Continuing to next stage..."
            
            status_out = gr.Textbox(label="Status", interactive=False)
            continue_btn.click(on_continue, outputs=[status_out])
            return panel        

        # Approve button with handler
        approve_btn = gr.Button("Apply Decisions & Continue", variant="primary")
        status_out = gr.Textbox(
            label="Status",
            value="Review and decide for each quarantined field, then click 'Apply Decisions & Continue'.",
            interactive=False
        )        

        def on_approve(*values):
            """Process operator decisions for all quarantined fields.
            
            Args:
                *values: Alternating sequence of (value, action) for each quarantined field
                
            Returns:
                str: Status message
            """

            # Rebuild papers list with quarantine decisions applied
            updated_papers = []
            value_idx = 0
        
            for paper in papers:
                pmid = paper.get("pmid", "")
                extracted = dict(paper.get("extracted_data") or {})
                quarantined = list(paper.get("quarantined_fields") or [])               

                # Process each quarantined field of this paper
                remaining_quarantined = []
                for qf in quarantined:
                    field_name = qf.get("field_name", "")
                    
                    # Find the corresponding inputs for this (pmid, field_name) pair
                    found_value = None
                    found_action = None
                    for pid, fn, vi, ar in quarantine_inputs:
                        if pid == pmid and fn == field_name:
                            # value_idx points to value_input, value_idx+1 to action_radio
                            if value_idx < len(values):
                                found_value = values[value_idx]
                            if value_idx + 1 < len(values):
                                found_action = values[value_idx + 1]
                            value_idx += 2
                            break                    

                    # Apply decision
                    if found_action == "accept":
                        # Promote original value to extracted_data
                        extracted[field_name] = qf.get("value", "")
                    elif found_action == "edit":
                        # Promote edited value to extracted_data
                        if found_value is not None:
                            extracted[field_name] = found_value
                        else:
                            # Fallback: keep in quarantine if no value provided
                            remaining_quarantined.append(qf)
                    elif found_action == "discard":
                        # Keep in quarantine
                        remaining_quarantined.append(qf)
                    else:
                        # Default: keep in quarantine if action not recognized
                        remaining_quarantined.append(qf)
                
                updated_papers.append({
                    **paper,
                    "extracted_data": extracted,
                    "quarantined_fields": remaining_quarantined,
                })

            # Count decisions for status message
            accepted_count = sum(1 for p in updated_papers 
                                for f in (p.get("extracted_data") or {}).keys()
                                if f.startswith("TC"))
            remaining_count = sum(len(p.get("quarantined_fields", [])) 
                                 for p in updated_papers)            

            # Signal the UI handler to resume with updated papers
            ui_handler.resume({**data, "papers": updated_papers, "action": "approve"})
            return f"Decisions applied. {accepted_count} TEC fields promoted to extracted_data. {remaining_count} fields remain in quarantine. Pipeline continuing..."
        
        # Build flat list of inputs for the click handler
        # Gradio expects a flat list of components, alternating value and action
        flat_inputs = []
        for _, _, vi, ar in quarantine_inputs:
            flat_inputs.extend([vi, ar])
        
        approve_btn.click(on_approve, inputs=flat_inputs, outputs=[status_out])
   
    return panel
