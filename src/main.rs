use axum::{
    extract::{Multipart, State, DefaultBodyLimit, Query},
    routing::{get, post},
    Json, Router,
};
use rusqlite::{params, Connection, Result as SqlResult};
use serde::{Deserialize, Serialize};
use std::{env, net::SocketAddr, sync::Arc};
use tower_http::{cors::CorsLayer, services::ServeDir};
use base64::{Engine as _, engine::general_purpose};
use tokio::fs::File;
use tokio::io::AsyncWriteExt;

#[derive(Serialize, Deserialize, Clone, Debug)]
struct KnowledgeEntity {
    concept: String,
    relevance: u8,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct ProcessedNode {
    id: String,
    summary: String,
    entities: Vec<KnowledgeEntity>,
    raw_source: String,
}

#[derive(Deserialize)]
struct CompileRequest {
    title: String,
    search_term: String, // Compiles all nodes matching this topic
}

#[derive(Deserialize)]
struct IngestionRequest {
    raw_text: String,
}

#[derive(Deserialize)]
struct SearchParam {
    q: String,
}

#[derive(Serialize)]
struct NodeResponse {
    status: String,
    node_id: String,
}

#[derive(Serialize)]
struct GeminiPart { text: String }
#[derive(Serialize)]
struct GeminiContent { parts: Vec<GeminiPart> }
#[derive(Serialize)]
struct GeminiRequest { contents: Vec<GeminiContent> }

#[derive(Deserialize, Debug)]
struct GeminiResponse { candidates: Vec<Candidate> }
#[derive(Deserialize, Debug)]
struct Candidate { content: ContentResponse }
#[derive(Deserialize, Debug)]
struct ContentResponse { parts: Vec<PartResponse> }
#[derive(Deserialize, Debug)]
struct PartResponse { text: Option<String> }

struct AppState {
    api_key: String,
    db_path: String,
}

fn init_db(db_path: &str) -> rusqlite::Result<()> {
    let conn = rusqlite::Connection::open(db_path)?;
    
    // Core structural tables
    conn.execute(
        "CREATE TABLE IF NOT EXISTS nodes (
            id TEXT PRIMARY KEY,
            summary TEXT,
            raw_source TEXT
        )",
        [],
    )?;

    conn.execute(
        "CREATE TABLE IF NOT EXISTS entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            node_id TEXT,
            concept TEXT,
            relevance INTEGER,
            FOREIGN KEY(node_id) REFERENCES nodes(id)
        )",
        [],
    )?;

    // FTS5 Virtual Table for sub-millisecond search
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
            id UNINDEXED, 
            summary, 
            raw_source, 
            content='nodes', 
            content_rowid='rowid'
        )",
        [],
    )?;

    // Automated triggers to keep the search index perfectly synced
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
            INSERT INTO nodes_fts(rowid, id, summary, raw_source) 
            VALUES (new.rowid, new.id, new.summary, new.raw_source);
        END;",
        [],
    )?;

    Ok(())
}

#[tokio::main]
async fn main() {
    let api_key = env::var("GEMINI_API_KEY").unwrap_or_default();
    let db_path = "vault.db".to_string();

    // Initialize the physical database on disk
    init_db(&db_path).expect("Failed to initialize SQLite vault");

    let shared_state = Arc::new(AppState {
        api_key,
        db_path,
    });

    let _ = tokio::fs::create_dir_all("assets").await;

    let app = Router::new()
        .fallback_service(ServeDir::new("assets"))
        .route("/api/ingest", post(handle_ingestion))
        .route("/api/voice-ingest", post(handle_voice_ingestion))
        .route("/api/search", get(search_nodes))
        .route("/api/compile", post(compile_book)) 
        .route("/api/nodes", get(get_all_nodes))
        .layer(DefaultBodyLimit::max(64 * 64 *1024))
        .layer(CorsLayer::permissive())
        .with_state(shared_state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    println!("Knowledge Node + Vault Online // Port 3000");
    
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn handle_ingestion(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<IngestionRequest>,
) -> Result<Json<NodeResponse>, (http::StatusCode, String)> {
    
    if state.api_key.is_empty() {
        return Err((http::StatusCode::UNAUTHORIZED, String::from("API key missing")));
    }

    let client = reqwest::Client::new();
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={}", 
        state.api_key
    );

    let system_instruction = String::from("You are a data extraction engine. Analyze the following text. Return ONLY a raw JSON object with two keys: summary, and entities. The entities key must be an array of objects containing concept and relevance score out of 100.");
    let combined_prompt = format!("{} \n\n Text: {}", system_instruction, payload.raw_text);

    let request_body = GeminiRequest {
        contents: vec![GeminiContent {
            parts: vec![GeminiPart { text: combined_prompt }],
        }],
    };

    let response = client.post(&url)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?;

    let json_res = response.json::<GeminiResponse>().await
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let raw_extracted_text = json_res.candidates.first()
        .and_then(|c| c.content.parts.first())
        .and_then(|p| p.text.clone())
        .unwrap_or_default();

    let clean_json_string = raw_extracted_text.replace("```json", "").replace("```", "").trim().to_string();
    
    let parsed_intelligence: serde_json::Value = serde_json::from_str(&clean_json_string)
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let node_id = uuid::Uuid::new_v4().to_string();
    let node_id_clone = node_id.clone();
    
    let entities_val = parsed_intelligence["entities"].clone();
    let entities: Vec<KnowledgeEntity> = serde_json::from_value(entities_val).unwrap_or_default();
    
    let summary = parsed_intelligence["summary"].as_str().unwrap_or_default().to_string();
    let raw_source = payload.raw_text.clone();
    let db_path = state.db_path.clone();

    // Offload the blocking disk I/O to a worker thread
    tokio::task::spawn_blocking(move || -> std::result::Result<(), String> {
        let mut conn = Connection::open(db_path).map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;

        tx.execute(
            "INSERT INTO nodes (id, summary, raw_source) VALUES (?1, ?2, ?3)",
            params![node_id_clone, summary, raw_source],
        ).map_err(|e| e.to_string())?;

        for entity in entities {
            tx.execute(
                "INSERT INTO entities (node_id, concept, relevance) VALUES (?1, ?2, ?3)",
                params![node_id_clone, entity.concept, entity.relevance],
            ).map_err(|e| e.to_string())?;
        }

        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    })
    .await
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(NodeResponse {
        status: String::from("Node permanently locked into SQLite vault"),
        node_id,
    }))
}

async fn get_all_nodes(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<ProcessedNode>>, (http::StatusCode, String)> {
    let db_path = state.db_path.clone();

    // Query the disk on a worker thread
    let nodes = tokio::task::spawn_blocking(move || -> std::result::Result<Vec<ProcessedNode>, String> {
        let conn = Connection::open(db_path).map_err(|e| e.to_string())?;
        
        let mut stmt = conn.prepare("SELECT id, summary, raw_source FROM nodes").map_err(|e| e.to_string())?;
        let node_iter = stmt.query_map([], |row| {
            let id: String = row.get(0)?;
            let summary: String = row.get(1)?;
            let raw_source: String = row.get(2)?;
            Ok((id, summary, raw_source))
        }).map_err(|e| e.to_string())?;

        let mut result = Vec::new();
        for node_data in node_iter {
            if let Ok((id, summary, raw_source)) = node_data {
                let mut ent_stmt = conn.prepare("SELECT concept, relevance FROM entities WHERE node_id = ?1").unwrap();
                let entities: Vec<KnowledgeEntity> = ent_stmt.query_map(params![id], |erow| {
                    Ok(KnowledgeEntity {
                        concept: erow.get(0)?,
                        relevance: erow.get(1)?,
                    })
                }).unwrap().map(|e| e.unwrap()).collect();

                result.push(ProcessedNode { id, summary, entities, raw_source });
            }
        }
        Ok(result)
    })
    .await
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(nodes))
}

async fn handle_voice_ingestion(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<NodeResponse>, (http::StatusCode, String)> {
    
    if state.api_key.is_empty() {
        return Err((http::StatusCode::UNAUTHORIZED, String::from("API key missing")));
    }

    let mut audio_bytes = Vec::new();
    let mut mime_type = String::from("audio/webm");

    // Extract the audio payload from the frontend
    while let Some(field) = multipart.next_field().await.map_err(|e| (http::StatusCode::BAD_REQUEST, e.to_string()))? {
        if field.name() == Some("audio") {
            mime_type = field.content_type().unwrap_or("audio/webm").to_string();
            audio_bytes = field.bytes().await.map_err(|e| (http::StatusCode::BAD_REQUEST, e.to_string()))?.to_vec();
            break;
        }
    }

    let base64_audio = general_purpose::STANDARD.encode(&audio_bytes);

    let client = reqwest::Client::new();
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={}", 
        state.api_key
    );

    let system_instruction = "You are a voice-to-knowledge extraction engine. Listen to this audio note. Transcribe the core ideas and extract the technical concepts. Return ONLY a raw JSON object with two keys: summary (the transcription/summary), and entities (an array of objects containing concept and relevance score out of 100). Do not use markdown blocks.";

    // Constructing the exact JSON payload expected by Gemini for inline data
    let request_body = serde_json::json!({
        "contents": [{
            "parts": [
                { "text": system_instruction },
                { "inlineData": { "mimeType": mime_type, "data": base64_audio } }
            ]
        }]
    });

let response = client.post(&url)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?;

    let status = response.status();
    let json_res: serde_json::Value = response.json().await
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // NEW: Catch Gemini API errors so Rust doesn't panic
    if !status.is_success() {
        let err_msg = json_res["error"]["message"].as_str().unwrap_or("Unknown Gemini Error");
        return Err((status, format!("Gemini API Error: {}", err_msg)));
    }

    let raw_extracted_text = json_res["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .unwrap_or_default();

    let clean_json_string = raw_extracted_text.replace("```json", "").replace("```", "").trim().to_string();
    
    let parsed_intelligence: serde_json::Value = serde_json::from_str(&clean_json_string)
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to parse AI JSON: {}", e)))?;

    let node_id = uuid::Uuid::new_v4().to_string();
    let node_id_clone = node_id.clone();
    
    let entities_val = parsed_intelligence["entities"].clone();
    let entities: Vec<KnowledgeEntity> = serde_json::from_value(entities_val).unwrap_or_default();
    let summary = parsed_intelligence["summary"].as_str().unwrap_or_default().to_string();
    let db_path = state.db_path.clone();

    // Lock it into the vault
    tokio::task::spawn_blocking(move || -> std::result::Result<(), String> {
        let mut conn = rusqlite::Connection::open(db_path).map_err(|e| e.to_string())?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;

        tx.execute(
            "INSERT INTO nodes (id, summary, raw_source) VALUES (?1, ?2, ?3)",
            rusqlite::params![node_id_clone, summary, "Voice Audio Ingestion"],
        ).map_err(|e| e.to_string())?;

        for entity in entities {
            tx.execute(
                "INSERT INTO entities (node_id, concept, relevance) VALUES (?1, ?2, ?3)",
                rusqlite::params![node_id_clone, entity.concept, entity.relevance],
            ).map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    })
    .await
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(NodeResponse { status: String::from("Voice node locked"), node_id }))
}


async fn search_nodes(
    State(state): State<Arc<AppState>>,
    Query(params): Query<SearchParam>,
) -> Result<Json<Vec<ProcessedNode>>, (http::StatusCode, String)> {
    let db_path = state.db_path.clone();
    let search_term = params.q.clone();

    let nodes = tokio::task::spawn_blocking(move || -> std::result::Result<Vec<ProcessedNode>, String> {
        let conn = rusqlite::Connection::open(db_path).map_err(|e| e.to_string())?;
        
        // Use FTS5 MATCH operator and order by built-in rank
        let query = "SELECT id, summary, raw_source FROM nodes_fts WHERE nodes_fts MATCH ?1 ORDER BY rank";
        let mut stmt = conn.prepare(query).map_err(|e| e.to_string())?;
        
        let node_iter = stmt.query_map([&search_term], |row| {
            let id: String = row.get(0)?;
            let summary: String = row.get(1)?;
            let raw_source: String = row.get(2)?;
            Ok((id, summary, raw_source))
        }).map_err(|e| e.to_string())?;

        let mut result = Vec::new();
        for node_data in node_iter {
            if let Ok((id, summary, raw_source)) = node_data {
                let mut ent_stmt = conn.prepare("SELECT concept, relevance FROM entities WHERE node_id = ?1").unwrap();
                let entities: Vec<KnowledgeEntity> = ent_stmt.query_map([&id], |erow| {
                    Ok(KnowledgeEntity {
                        concept: erow.get(0)?,
                        relevance: erow.get(1)?,
                    })
                }).unwrap().map(|e| e.unwrap()).collect();

                result.push(ProcessedNode { id, summary, entities, raw_source });
            }
        }
        Ok(result)
    })
    .await
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(nodes))
}

async fn compile_book(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CompileRequest>,
) -> Result<Json<serde_json::Value>, (http::StatusCode, String)> {
    let db_path = state.db_path.clone();
    let search_term = payload.search_term.clone();
    let title = payload.title.clone();

    // Fetch matching content from FTS5 vault
    let nodes = tokio::task::spawn_blocking(move || -> std::result::Result<Vec<(String, String)>, String> {
        let conn = rusqlite::Connection::open(db_path).map_err(|e| e.to_string())?;
        let query = "SELECT id, summary FROM nodes_fts WHERE nodes_fts MATCH ?1";
        let mut stmt = conn.prepare(query).map_err(|e| e.to_string())?;
        
        let node_iter = stmt.query_map([&search_term], |row| {
            Ok((row.get(0)?, row.get(1)?))
        }).map_err(|e| e.to_string())?;

        let mut result = Vec::new();
        for node in node_iter {
            if let Ok(data) = node {
                result.push(data);
            }
        }
        Ok(result)
    })
    .await
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e))?;

    if nodes.is_empty() {
        return Err((http::StatusCode::NOT_FOUND, String::from("No nodes found matching that search term.")));
    }

    // Build markdown payload in memory
    let mut markdown_content = format!("# {}\n\n*Compiled automatically by Sovereign Knowledge Node*\n\n---\n\n", title);
    
    for (index, (_id, summary)) in nodes.iter().enumerate() {
        markdown_content.push_str(&format!("## Chapter {}\n\n", index + 1));
        markdown_content.push_str(&format!("{}\n\n", summary));
        markdown_content.push_str("---\n\n");
    }

    // Sanitize filename and write directly to physical storage
    let filename = format!("{}.md", title.to_lowercase().replace(" ", "_"));
    let mut file = File::create(&filename).await
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to create file: {}", e)))?;
        
    file.write_all(markdown_content.as_bytes()).await
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to write content: {}", e)))?;

    Ok(Json(serde_json::json!({
        "status": "Compilation complete",
        "file_saved": filename,
        "chapters_compiled": nodes.len()
    })))
}