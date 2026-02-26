def chunk_text_with_metadata(passages, chunk_size=700):

    chunks = []

    for i, text in enumerate(passages):
        for j in range(0, len(text), chunk_size):
            chunks.append({
                "text": text[j:j+chunk_size],
                "pages": [i+1],
                "sections": [],
            })

    return chunks