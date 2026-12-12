# Architecture

AeroMind AI processes drone inspection data in five stages:

1. **Data collection** - camera frames, GPS and sensor readings (simulation first, real drone later)
2. **Computer vision** - YOLOv8 + OpenCV + ByteTrack detect objects and visual defects
3. **Anomaly detection** - scikit-learn (Isolation Forest) flags abnormal sensor readings
4. **RAG assistant** - LangChain + ChromaDB search technical manuals and past inspection reports
5. **LLM report generator** - combines all results into an operator-friendly report

> The LLM does not prove the cause of a defect. It connects CV and sensor results with
> technical documents and cites its sources. The final decision belongs to the operator.
